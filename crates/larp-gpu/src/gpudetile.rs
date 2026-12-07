//! Compute detiling for complete 2D mip chains. The shader uses the same
//! tile address decomposition as Layout, following fxceless/victory-fork
//! commit 3461f52. Jobs are only consumed by the Direct queue's mip drain.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, OnceLock};

use larp_formats::texture::Layout;
use windows::Win32::Graphics::Direct3D12::*;

use crate::host::{self, Host};
use crate::hostmem::Pool;

const SHADER: &str = r"
ByteAddressBuffer tiled : register(t0);
RWByteAddressBuffer outputBytes : register(u0);

cbuffer Job : register(b0) {
    uint mipBase, blockWidth, blockHeight, blocksPerRow;
    uint blockBytes, tailX, tailY, elementWords;
    uint rowWords, rows, destBase, destPitch;
    uint tableX, tableY;
};

[numthreads(64, 1, 1)]
void main(uint3 id : SV_DispatchThreadID) {
    if (id.x >= rowWords || id.y >= rows) return;
    uint x = id.x / elementWords + tailX;
    uint y = id.y + tailY;
    uint block = (y / blockHeight) * blocksPerRow + x / blockWidth;
    uint src = mipBase + block * blockBytes
        + tiled.Load(tableX + 4 * (x % blockWidth))
        + tiled.Load(tableY + 4 * (y % blockHeight))
        + 4 * (id.x % elementWords);
    outputBytes.Store(destBase + id.y * destPitch + 4 * id.x, tiled.Load(src));
}
";

const WORDS: usize = 14;
const MAX_BYTES: u64 = 32 << 20;
const MIN_BYTES: u64 = 256 << 10;
const BUDGET: u64 = 128 << 20;

pub(crate) fn enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("LARP_LOWCPU_GPU_DETILE").as_deref() == Ok("1"))
}

struct Pipeline {
    root: ID3D12RootSignature,
    state: ID3D12PipelineState,
}

impl Pipeline {
    fn new(device: &ID3D12Device) -> windows::core::Result<Self> {
        let code = host::compile(
            SHADER,
            windows::core::s!("main"),
            windows::core::s!("cs_5_1"),
        )?;
        let root = host::root_signature_from_params(
            device,
            &[
                host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, 0),
                host::root_param_descriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, 0),
                host::root_param_constants(0, WORDS as u32),
            ],
        )?;
        // SAFETY: the root signature and bytecode both live through PSO creation.
        let state = unsafe {
            device.CreateComputePipelineState(&D3D12_COMPUTE_PIPELINE_STATE_DESC {
                pRootSignature: std::mem::transmute_copy(&root),
                CS: D3D12_SHADER_BYTECODE {
                    pShaderBytecode: code.as_ptr().cast(),
                    BytecodeLength: code.len(),
                },
                ..Default::default()
            })?
        };
        Ok(Self { root, state })
    }
}

static PIPELINE: OnceLock<Option<Pipeline>> = OnceLock::new();

struct Buffers {
    input: ID3D12Resource,
    mapped: usize,
    output: ID3D12Resource,
    input_capacity: u64,
    output_capacity: u64,
}

#[derive(Default)]
struct StagingPool {
    free: Vec<Buffers>,
    allocated: u64,
}

static STAGING: Mutex<StagingPool> = Mutex::new(StagingPool {
    free: Vec::new(),
    allocated: 0,
});

impl Buffers {
    fn take(
        host: &Host,
        input_bytes: u64,
        output_bytes: u64,
    ) -> Option<Self> {
        let input_capacity =
            input_bytes.next_power_of_two().max(64 << 10);

        let output_capacity =
            output_bytes.next_power_of_two().max(64 << 10);

        let required = input_capacity + output_capacity;

        if required > BUDGET {
            return None;
        }

        let mut evicted = Vec::new();

        let mut pool = STAGING
            .lock()
            .unwrap_or_else(|e| e.into_inner());

        if let Some(i) = pool
            .free
            .iter()
            .enumerate()
            .filter(|(_, b)| {
                b.input_capacity >= input_capacity
                    && b.output_capacity >= output_capacity
            })
            .min_by_key(|(_, b)| {
                b.input_capacity + b.output_capacity
            })
            .map(|(i, _)| i)
        {
            return Some(pool.free.swap_remove(i));
        }

        while pool.allocated + required > BUDGET {
            let Some(old) = pool.free.pop() else {
                drop(pool);
                drop(evicted);
                return None;
            };

            pool.allocated -=
                old.input_capacity + old.output_capacity;

            evicted.push(old);
        }

        pool.allocated += required;

        // Release D3D12 resources outside the mutex.
        drop(pool);
        drop(evicted);

        let result = (|| {
            let (input, mapped) =
                host.upload_buffer(Pool::Upload, input_capacity)?;

            let output =
                host.uav_buffer(Pool::Textures, output_capacity)?;

            Some(Self {
                input,
                mapped: mapped as usize,
                output,
                input_capacity,
                output_capacity,
            })
        })();

        if result.is_none() {
            STAGING
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .allocated -= required;
        }

        result
    }
}

#[derive(Debug)]
pub(crate) enum Fallback {
    Ineligible,
    Layout,
    Initialization,
    Staging,
    Small,
}

pub(crate) struct Job {
    pipeline: &'static Pipeline,
    buffers: Option<Buffers>,
    plan: Plan,
}

struct Plan {
    work: Vec<[u32; WORDS]>,
    input_size: u64,
    output_size: u64,
    table_x: usize,
    table_y: usize,
    bytes: u64,
}

impl Drop for Job {
    fn drop(&mut self) {
        if let Some(buffers) = self.buffers.take() {
            STAGING
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .free
                .push(buffers);
        }
    }
}

impl Plan {
    fn new(
        layout: &Layout,
        parts: impl Iterator<Item = (u32, u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u32, u64)>,
    ) -> Result<Self, Fallback> {
        let [xs, ys] = layout.pattern_tables_2d().ok_or(Fallback::Layout)?;
        let n = layout.desc.element_bytes;
        if !matches!(n, 4 | 8 | 16) || layout.desc.samples != 1 || layout.size > MAX_BYTES {
            return Err(Fallback::Layout);
        }
        let table_x = layout.size.next_multiple_of(4);
        let table_y = table_x + xs.len() as u64 * 4;
        let input_size = table_y + ys.len() as u64 * 4;
        let mut output_size = 0;
        let mut bytes = 0;
        let mut work = Vec::new();
        for (mip, slice, dest, rows, row_bytes) in parts {
            let m = &layout.mips[mip as usize];
            let f = dest.Footprint;
            if f.Depth != 1
                || rows == 0
                || rows != m.height
                || row_bytes != u64::from(m.width) * u64::from(n)
                || row_bytes > u64::from(f.RowPitch)
                || row_bytes.div_ceil(256) > 65535
                || rows > 65535
                || m.tail.is_some_and(|tail| tail.z != 0)
            {
                return Err(Fallback::Layout);
            }
            let end = dest.Offset + u64::from(f.RowPitch) * u64::from(rows - 1) + row_bytes;
            output_size = output_size.max(end);
            if output_size > MAX_BYTES {
                return Err(Fallback::Staging);
            }
            bytes += row_bytes * u64::from(rows);
            work.push([
                (u64::from(slice) * layout.slice_size + m.offset) as u32,
                layout.block[0],
                layout.block[1],
                m.pitch / layout.block[0],
                layout.alignment as u32,
                m.tail.map_or(0, |t| t.x),
                m.tail.map_or(0, |t| t.y),
                n / 4,
                row_bytes as u32 / 4,
                rows,
                dest.Offset as u32,
                f.RowPitch,
                table_x as u32,
                table_y as u32,
            ]);
        }
        Ok(Self {
            work,
            input_size,
            output_size,
            table_x: table_x as usize,
            table_y: table_y as usize,
            bytes,
        })
    }

    fn fill(&self, buffers: &mut Buffers, tiled: &[u8], tables: [&[u32]; 2]) {
        let [xs, ys] = tables;
        // SAFETY: this job owns the mapped buffer, sized by the plan.
        unsafe {
            let ptr = buffers.mapped as *mut u8;
            std::ptr::copy_nonoverlapping(tiled.as_ptr(), ptr, tiled.len());
            std::ptr::copy_nonoverlapping(xs.as_ptr(), ptr.add(self.table_x).cast(), xs.len());
            std::ptr::copy_nonoverlapping(ys.as_ptr(), ptr.add(self.table_y).cast(), ys.len());
        }
    }
}

impl Job {
    pub(crate) fn new(
        layout: &Layout,
        tiled: &[u8],
        parts: impl Iterator<
            Item = (u32, u32, D3D12_PLACED_SUBRESOURCE_FOOTPRINT, u32, u64)
        > + Clone,
    ) -> Result<Self, Fallback> {

        // Early rejection before allocating the GPU work plan.
        let bytes = parts.clone().fold(
            0u64,
            |total, (_, _, _, rows, row_bytes)| {
                total.saturating_add(
                    row_bytes.saturating_mul(u64::from(rows))
                )
            },
        );

        if bytes < MIN_BYTES {
            return Err(Fallback::Small);
        }

        let plan = Plan::new(layout, parts)?;
        
        // Keep the original validation.
        if plan.bytes < MIN_BYTES {
            return Err(Fallback::Small);
        }

        let tiled = tiled.get(..layout.size as usize).ok_or(Fallback::Layout)?;
        let host = host::host().ok_or(Fallback::Initialization)?;
        let pipeline = PIPELINE
            .get_or_init(|| match Pipeline::new(&host.device) {
                Ok(pipeline) => Some(pipeline),
                Err(error) => {
                    tracing::warn!(%error, "GPU detile pipeline initialization failed");
                    None
                }
            })
            .as_ref()
            .ok_or(Fallback::Initialization)?;
        let mut buffers = Buffers::take(
            host,
            plan.input_size,
            plan.output_size,
        ).ok_or(Fallback::Staging)?;
        plan.fill(
            &mut buffers,
            tiled,
            layout.pattern_tables_2d().expect("validated layout"),
        );
        Ok(Self {
            pipeline,
            buffers: Some(buffers),
            plan,
        })
    }

    /// Records detiling and returns the linear copy source. The caller must
    /// restore COMMON after copying and retire the job behind this submission.
    pub(crate) fn record(&self, list: &ID3D12GraphicsCommandList) -> &ID3D12Resource {
        let b = self.buffers.as_ref().expect("live staging");
        // SAFETY: an open Direct list, exclusive buffers, and validated footprints.
        unsafe {
            list.ResourceBarrier(&[host::transition(
                &b.output,
                D3D12_RESOURCE_STATE_COMMON,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
            )]);
            list.SetComputeRootSignature(&self.pipeline.root);
            list.SetPipelineState(&self.pipeline.state);
            list.SetComputeRootShaderResourceView(0, b.input.GetGPUVirtualAddress());
            list.SetComputeRootUnorderedAccessView(1, b.output.GetGPUVirtualAddress());
            // Adjacent footprints may share only unused row padding. Dispatches write disjoint words.
            for work in &self.plan.work {
                list.SetComputeRoot32BitConstants(2, WORDS as u32, work.as_ptr().cast(), 0);
                list.Dispatch(work[8].div_ceil(64), work[9], 1);
            }
            list.ResourceBarrier(&[host::transition(
                &b.output,
                D3D12_RESOURCE_STATE_UNORDERED_ACCESS,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
        }
        &b.output
    }

    pub(crate) fn restore(output: &ID3D12Resource, list: &ID3D12GraphicsCommandList) {
        // SAFETY: the output is in COPY_SOURCE following record.
        unsafe {
            list.ResourceBarrier(&[host::transition(
                output,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
                D3D12_RESOURCE_STATE_COMMON,
            )]);
        }
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.plan.bytes
    }
}

#[repr(align(128))]
struct Counters([AtomicU64; 7]);

static CPU: [Counters; 32] = [const { Counters([const { AtomicU64::new(0) }; 7]) }; 32];
thread_local! {
    static CPU_COUNTS: &'static Counters = {
        static NEXT: AtomicU64 = AtomicU64::new(0);
        &CPU[NEXT.fetch_add(1, Relaxed) as usize % CPU.len()]
    };
}

pub(crate) fn cpu(bytes: u64, fallback: Option<Fallback>) {
    CPU_COUNTS.with(|counts| {
        counts.0[0].fetch_add(1, Relaxed);
        counts.0[1].fetch_add(bytes, Relaxed);
        if let Some(reason) = fallback {
            counts.0[2 + reason as usize].fetch_add(1, Relaxed);
        }
    });
}

pub(crate) fn submitted(jobs: u64, bytes: u64) {
    // mips_send is serialized by the graphics submission path.
    static GPU_JOBS: AtomicU64 = AtomicU64::new(0);
    static GPU_BYTES: AtomicU64 = AtomicU64::new(0);
    static LAST: AtomicU64 = AtomicU64::new(0);
    if jobs != 0 {
        GPU_JOBS.fetch_add(jobs, Relaxed);
        GPU_BYTES.fetch_add(bytes, Relaxed);
    }
    let now = crate::frame::current() as u64 + 1;
    let last = LAST.load(Relaxed);
    if now >= last + 120 || (last == 0 && jobs != 0) {
        LAST.store(now, Relaxed);
        let [
            cpu_jobs,
            cpu_bytes,
            ineligible,
            layout,
            initialization,
            staging,
            small,
        ] = std::array::from_fn(|i| {
            CPU.iter()
                .map(|counts| counts.0[i].swap(0, Relaxed))
                .sum::<u64>()
        });
        let gpu_jobs = GPU_JOBS.swap(0, Relaxed);
        let gpu_bytes = GPU_BYTES.swap(0, Relaxed);
        if cpu_jobs + gpu_jobs > 0 {
            tracing::info!(
                cpu_jobs,
                cpu_bytes,
                gpu_jobs,
                gpu_bytes,
                ineligible,
                layout,
                initialization,
                staging,
                small,
                "texture detile totals since last report"
            );
        }
    }
}

#[cfg(test)]
mod tests;
