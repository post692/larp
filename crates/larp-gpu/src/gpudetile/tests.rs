use super::*;
use larp_formats::texture::{Desc, Dimension, Swizzle};
use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
use windows::Win32::Graphics::Dxgi::Common::*;
use windows::Win32::Graphics::Dxgi::{
    CreateDXGIFactory2, DXGI_CREATE_FACTORY_FLAGS, IDXGIAdapter, IDXGIFactory4,
};
use windows::core::Interface;

fn cases() -> impl Iterator<Item = (Layout, DXGI_FORMAT)> {
    [
        (Swizzle::SW_256B_S, 4, 1, DXGI_FORMAT_R8G8B8A8_UNORM),
        (Swizzle::SW_256B_D, 8, 1, DXGI_FORMAT_R16G16B16A16_FLOAT),
        (Swizzle::SW_4KB_D, 8, 1, DXGI_FORMAT_R16G16B16A16_FLOAT),
        (Swizzle::SW_64KB_S, 16, 1, DXGI_FORMAT_R32G32B32A32_FLOAT),
        (Swizzle::SW_64KB_D, 8, 4, DXGI_FORMAT_BC1_UNORM),
        (Swizzle::SW_4KB_S, 16, 4, DXGI_FORMAT_BC7_UNORM),
    ]
    .into_iter()
    .map(|(swizzle, element_bytes, block, format)| {
        let layout = Layout::new(&Desc {
            dimension: Dimension::Tex2d,
            width: if block == 4 { 332 } else { 333 },
            height: if block == 4 { 180 } else { 179 },
            depth: 2,
            mips: 9,
            element_bytes,
            block,
            samples: 1,
            swizzle,
        })
        .unwrap();
        (layout, format)
    })
}

fn texture_desc(layout: &Layout, format: DXGI_FORMAT) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
        Width: u64::from(layout.desc.width),
        Height: layout.desc.height,
        DepthOrArraySize: layout.desc.depth as u16,
        MipLevels: layout.desc.mips as u16,
        Format: format,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        ..Default::default()
    }
}

#[test]
fn addresses_match_cpu_for_padded_rows_and_mip_tails() {
    for (layout, _) in cases() {
        let [xs, ys] = layout.pattern_tables_2d().unwrap();
        for slice in 0..layout.slices {
            for (mip, m) in layout.mips.iter().enumerate() {
                let row_bytes = m.width * layout.desc.element_bytes;
                let footprint = D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                    Offset: 512,
                    Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                        RowPitch: row_bytes.next_multiple_of(256),
                        Depth: 1,
                        ..Default::default()
                    },
                };
                let plan = Plan::new(
                    &layout,
                    [(mip as u32, slice, footprint, m.height, u64::from(row_bytes))].into_iter(),
                )
                .unwrap();
                let [base, bw, bh, blocks, tile, tx, ty, ..] = plan.work[0];
                for y in 0..m.height {
                    for x in 0..m.width {
                        let (xx, yy) = (x + tx, y + ty);
                        let offset = base
                            + ((yy / bh) * blocks + xx / bw) * tile
                            + xs[(xx % bw) as usize]
                            + ys[(yy % bh) as usize];
                        assert_eq!(
                            u64::from(offset),
                            layout.offset(mip as u32, x, y, slice).unwrap()
                        );
                    }
                }
            }
        }
    }
}

fn resource(
    device: &ID3D12Device,
    desc: &D3D12_RESOURCE_DESC,
    heap: D3D12_HEAP_TYPE,
    state: D3D12_RESOURCE_STATES,
) -> ID3D12Resource {
    let mut out = None;
    // SAFETY: valid committed resource descriptors and writable output.
    unsafe {
        device
            .CreateCommittedResource(
                &D3D12_HEAP_PROPERTIES {
                    Type: heap,
                    CreationNodeMask: 1,
                    VisibleNodeMask: 1,
                    ..Default::default()
                },
                D3D12_HEAP_FLAG_NONE,
                desc,
                state,
                None,
                &mut out,
            )
            .unwrap();
    }
    out.unwrap()
}

fn buffer_desc(bytes: u64, flags: D3D12_RESOURCE_FLAGS) -> D3D12_RESOURCE_DESC {
    D3D12_RESOURCE_DESC {
        Dimension: D3D12_RESOURCE_DIMENSION_BUFFER,
        Width: bytes,
        Height: 1,
        DepthOrArraySize: 1,
        MipLevels: 1,
        SampleDesc: DXGI_SAMPLE_DESC {
            Count: 1,
            Quality: 0,
        },
        Layout: D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
        Flags: flags,
        ..Default::default()
    }
}

#[test]
fn warp_detile_texture_matches_cpu() {
    static WARP_PIPELINE: OnceLock<Pipeline> = OnceLock::new();
    // SAFETY: all resources remain alive through the fence. Copy footprints
    // come from the device and maps are accessed only within their buffers.
    unsafe {
        let factory: IDXGIFactory4 = CreateDXGIFactory2(DXGI_CREATE_FACTORY_FLAGS(0)).unwrap();
        let adapter: IDXGIAdapter = factory.EnumWarpAdapter().unwrap();
        let mut device: Option<ID3D12Device> = None;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).unwrap();
        let device = device.unwrap();
        let pipeline = WARP_PIPELINE.get_or_init(|| Pipeline::new(&device).unwrap());
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC::default())
            .unwrap();
        for (layout, format) in cases() {
            let desc = texture_desc(&layout, format);
            let count = (layout.desc.mips * layout.slices) as usize;
            let mut footprints = vec![D3D12_PLACED_SUBRESOURCE_FOOTPRINT::default(); count];
            let mut rows = vec![0; count];
            let mut row_bytes = vec![0; count];
            let mut total = 0;
            device.GetCopyableFootprints(
                &desc,
                0,
                count as u32,
                0,
                Some(footprints.as_mut_ptr()),
                Some(rows.as_mut_ptr()),
                Some(row_bytes.as_mut_ptr()),
                Some(&mut total),
            );
            let plan = Plan::new(
                &layout,
                (0..count).map(|i| {
                    (
                        i as u32 % layout.desc.mips,
                        i as u32 / layout.desc.mips,
                        footprints[i],
                        rows[i],
                        row_bytes[i],
                    )
                }),
            )
            .unwrap();
            let input = resource(
                &device,
                &buffer_desc(plan.input_size, D3D12_RESOURCE_FLAG_NONE),
                D3D12_HEAP_TYPE_UPLOAD,
                D3D12_RESOURCE_STATE_GENERIC_READ,
            );
            let output = resource(
                &device,
                &buffer_desc(total, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS),
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COMMON,
            );
            let readback = resource(
                &device,
                &buffer_desc(total, D3D12_RESOURCE_FLAG_NONE),
                D3D12_HEAP_TYPE_READBACK,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            let texture = resource(
                &device,
                &desc,
                D3D12_HEAP_TYPE_DEFAULT,
                D3D12_RESOURCE_STATE_COPY_DEST,
            );
            let tiled: Vec<u8> = (0..layout.size)
                .map(|i| {
                    let mixed = i.wrapping_mul(0x9e37_79b9) ^ (i >> 5);
                    (mixed ^ (mixed >> 13) ^ (mixed >> 24)) as u8
                })
                .collect();
            let mut mapped = std::ptr::null_mut();
            input.Map(0, None, Some(&mut mapped)).unwrap();
            let mut buffers = Buffers {
                input,
                output,
                mapped: mapped as usize,
                input_capacity: plan.input_size,
                output_capacity: total,
            };
            plan.fill(&mut buffers, &tiled, layout.pattern_tables_2d().unwrap());
            let mut job = Job {
                pipeline,
                buffers: Some(buffers),
                plan,
            };
            let allocator: ID3D12CommandAllocator = device
                .CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT)
                .unwrap();
            let list: ID3D12GraphicsCommandList = device
                .CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None)
                .unwrap();
            let output = job.record(&list);
            let sub = |i| D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(&texture),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    SubresourceIndex: i,
                },
            };
            let placed = |buffer: &ID3D12Resource, i: usize| D3D12_TEXTURE_COPY_LOCATION {
                pResource: std::mem::transmute_copy(buffer),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: footprints[i],
                },
            };
            for i in 0..count {
                list.CopyTextureRegion(&sub(i as u32), 0, 0, 0, &placed(output, i), None);
            }
            Job::restore(output, &list);
            list.ResourceBarrier(&[host::transition(
                &texture,
                D3D12_RESOURCE_STATE_COPY_DEST,
                D3D12_RESOURCE_STATE_COPY_SOURCE,
            )]);
            for i in 0..count {
                list.CopyTextureRegion(&placed(&readback, i), 0, 0, 0, &sub(i as u32), None);
            }
            list.Close().unwrap();
            queue.ExecuteCommandLists(&[Some(list.cast::<ID3D12CommandList>().unwrap())]);
            let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
            queue.Signal(&fence, 1).unwrap();
            fence
                .SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default())
                .unwrap();
            device.GetDeviceRemovedReason().unwrap();
            let _buffers = job.buffers.take().unwrap();

            readback.Map(0, None, Some(&mut mapped)).unwrap();
            let downloaded = std::slice::from_raw_parts(mapped.cast::<u8>(), total as usize);
            for i in 0..count {
                let pitch = footprints[i].Footprint.RowPitch as usize;
                let mut cpu = vec![0; pitch * rows[i] as usize];
                layout
                    .detile(
                        &tiled,
                        i as u32 % layout.desc.mips,
                        i as u32 / layout.desc.mips,
                        &mut cpu,
                        pitch,
                        pitch * rows[i] as usize,
                    )
                    .unwrap();
                for row in 0..rows[i] as usize {
                    let size = row_bytes[i] as usize;
                    let at = footprints[i].Offset as usize + row * pitch;
                    assert_eq!(
                        &downloaded[at..at + size],
                        &cpu[row * pitch..row * pitch + size],
                        "format {format:?}, subresource {i}, row {row}"
                    );
                }
            }
            readback.Unmap(0, None);
        }
    }
}
