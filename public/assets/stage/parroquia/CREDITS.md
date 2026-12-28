# Credits: La Parroquia (calle Los Estadios, a Friday night)

All third-party source assets are from **Poly Haven** (https://polyhaven.com) and are licensed **CC0 1.0** (public domain dedication).
They were downloaded by `tools/stage/parroquia/fetch.py` and then cropped, made tileable, re-graded or re-packed by the stage pipeline.
No other third-party artwork is used.

| Asset | Type | Page | Downloaded file | License | Used for | Shipped in |
|---|---|---|---|---|---|---|
| kloofendal_48d_partly_cloudy_puresky | HDRI | https://polyhaven.com/a/kloofendal_48d_partly_cloudy_puresky | https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/16k%2B/kloofendal_48d_partly_cloudy_puresky_16k.hdr | CC0 1.0 | only the shapes of the clouds of the night sky (its light and its colours are computed) | sky.hdr, sky_1k.hdr, fondo.hdr, lm_*.webp, backdrop textures in stage.glb |
| asphalt_04 | texture | https://polyhaven.com/a/asphalt_04 | https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/asphalt_04/asphalt_04_diff_2k.jpg | CC0 1.0 | the street and the deck of the viaduct | stage.glb (maps derived from asphalt_04_diff_2k.jpg, asphalt_04_nor_gl_2k.jpg, asphalt_04_arm_2k.jpg, asphalt_04_disp_2k.jpg) |
| dirty_concrete | texture | https://polyhaven.com/a/dirty_concrete | https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/dirty_concrete/dirty_concrete_diff_2k.jpg | CC0 1.0 | sidewalk | stage.glb (maps derived from dirty_concrete_diff_2k.jpg, dirty_concrete_nor_gl_2k.jpg, dirty_concrete_arm_2k.jpg, dirty_concrete_disp_2k.jpg) |
| concrete_wall_008 | texture | https://polyhaven.com/a/concrete_wall_008 | https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/concrete_wall_008/concrete_wall_008_diff_2k.jpg | CC0 1.0 | viaduct: girders, parapet, columns | stage.glb (maps derived from concrete_wall_008_diff_2k.jpg, concrete_wall_008_nor_gl_2k.jpg, concrete_wall_008_arm_2k.jpg, concrete_wall_008_disp_2k.jpg) |
| large_red_bricks | texture | https://polyhaven.com/a/large_red_bricks | https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/large_red_bricks/large_red_bricks_diff_2k.jpg | CC0 1.0 | brick of the parish and of the guard house | stage.glb (maps derived from large_red_bricks_diff_2k.jpg, large_red_bricks_nor_gl_2k.jpg, large_red_bricks_arm_2k.jpg, large_red_bricks_disp_2k.jpg) |
| painted_plaster_wall | texture | https://polyhaven.com/a/painted_plaster_wall | https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/painted_plaster_wall/painted_plaster_wall_diff_2k.jpg | CC0 1.0 | tintable plaster | stage.glb (maps derived from painted_plaster_wall_diff_2k.jpg, painted_plaster_wall_nor_gl_2k.jpg, painted_plaster_wall_arm_2k.jpg, painted_plaster_wall_disp_2k.jpg) |
| green_metal_rust | texture | https://polyhaven.com/a/green_metal_rust | https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/green_metal_rust/green_metal_rust_diff_2k.jpg | CC0 1.0 | painted steel: gate, lamp posts, fence, cart (re-tinted) | stage.glb (maps derived from green_metal_rust_diff_2k.jpg, green_metal_rust_nor_gl_2k.jpg, green_metal_rust_arm_2k.jpg, green_metal_rust_disp_2k.jpg) |
| dirt | texture | https://polyhaven.com/a/dirt | https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/dirt/dirt_diff_2k.jpg | CC0 1.0 | ground under the viaduct | stage.glb (maps derived from dirt_diff_2k.jpg, dirt_nor_gl_2k.jpg, dirt_arm_2k.jpg, dirt_disp_2k.jpg) |
| leafy_grass | texture | https://polyhaven.com/a/leafy_grass | https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/leafy_grass/leafy_grass_diff_2k.jpg | CC0 1.0 | grass | stage.glb (maps derived from leafy_grass_diff_2k.jpg, leafy_grass_nor_gl_2k.jpg, leafy_grass_arm_2k.jpg, leafy_grass_disp_2k.jpg) |
| bark_brown_02 | texture | https://polyhaven.com/a/bark_brown_02 | https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/bark_brown_02/bark_brown_02_diff_2k.jpg | CC0 1.0 | trunks of the mangoes | stage.glb (maps derived from bark_brown_02_diff_2k.jpg, bark_brown_02_nor_gl_2k.jpg, bark_brown_02_arm_2k.jpg, bark_brown_02_disp_2k.jpg) |

## Made by the pipeline (no third-party source)

- The five cars (a hatchback, a compact sedan, a big old sedan, a short four wheel drive and a pick-up) are original designs: curves, panels, wheels, cabins and lamps come from code (`coche.py`, `armado.py`, `piezas.py`, `flota.py`). They carry no make, model name or badge.
- The sound systems, the hot dog cart, chairs, crates, coolers, motorbikes, the church, the gate, the guard house, the wall, the viaduct, the lamp posts and the trees: procedural geometry (`tools/stage/parroquia/*.py`).
- The parking building, the light towers of the stadium, the hills and the city in the distance: modelled and rendered by code (`lejos.py`).
- Paint and gaps of the cars, lamps, number plates, stickers, signs, billboards, street stains, puddles, leaves, razor wire and corrugated roofing: painted by code (`carro_tex.py`, `rotulos.py`, `decals.py`, `textures.py`, `follaje.py`).
- The street is based on real plans and photographs that were only looked at: none of them is part of any file. No seal, mural, emblem, logo or advertisement of a real institution or company is reproduced. All names on signs, plates, stickers and billboards are generic or invented.

## Fonts

Lettering is rasterised by the pipeline with fonts installed on the build machine and then weathered: Inter Display (SIL Open Font License 1.1), Caladea (Apache License 2.0), Carlito (SIL OFL 1.1) and JetBrains Mono (SIL OFL 1.1). No font file is shipped.
