# Credits: Cancha de Honor stage (UCV, nightfall)

All third-party source assets are from **Poly Haven** (https://polyhaven.com) and are licensed **CC0 1.0** (public domain dedication).
They were downloaded by `tools/stage/honor/fetch.py` and then cropped, made tileable, re-graded, rendered or re-packed by the stage pipeline.
No other third-party artwork is used.

| Asset | Type | Page | Downloaded file | License | Used for | Shipped in |
|---|---|---|---|---|---|---|
| belfast_sunset_puresky | HDRI | https://polyhaven.com/a/belfast_sunset_puresky | https://dl.polyhaven.org/file/ph-assets/HDRIs/hdr/8k/belfast_sunset_puresky_8k.hdr | CC0 1.0 | sky at nightfall, light of the sky and the sky behind the mountain (mirrored, turned, re-graded) | sky.hdr, sky_1k.hdr, lm_*.webp, backdrop textures in stage.glb |
| concrete_layers_02 | texture | https://polyhaven.com/a/concrete_layers_02 | https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/concrete_layers_02/concrete_layers_02_diff_2k.jpg | CC0 1.0 | board marked concrete of the stands, the porticos and the roof | stage.glb (maps derived from concrete_layers_02_diff_2k.jpg, concrete_layers_02_nor_gl_2k.jpg, concrete_layers_02_arm_2k.jpg, concrete_layers_02_disp_2k.jpg) |
| rough_concrete | texture | https://polyhaven.com/a/rough_concrete | https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/rough_concrete/rough_concrete_diff_2k.jpg | CC0 1.0 | grain of the painted court and of the worn concrete | stage.glb (maps derived from rough_concrete_diff_2k.jpg, rough_concrete_nor_gl_2k.jpg, rough_concrete_arm_2k.jpg, rough_concrete_disp_2k.jpg) |
| dirty_concrete | texture | https://polyhaven.com/a/dirty_concrete | https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/dirty_concrete/dirty_concrete_diff_2k.jpg | CC0 1.0 | floor of the court under the paint, smooth walls | stage.glb (maps derived from dirty_concrete_diff_2k.jpg, dirty_concrete_nor_gl_2k.jpg, dirty_concrete_arm_2k.jpg, dirty_concrete_disp_2k.jpg) |
| concrete_pavement | texture | https://polyhaven.com/a/concrete_pavement | https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/concrete_pavement/concrete_pavement_diff_2k.jpg | CC0 1.0 | cracks and grain of the court, plaza | stage.glb (maps derived from concrete_pavement_diff_2k.jpg, concrete_pavement_nor_gl_2k.jpg, concrete_pavement_arm_2k.jpg, concrete_pavement_disp_2k.jpg) |
| dirt | texture | https://polyhaven.com/a/dirt | https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/dirt/dirt_diff_2k.jpg | CC0 1.0 | bare ground under the trees | stage.glb (maps derived from dirt_diff_2k.jpg, dirt_nor_gl_2k.jpg, dirt_arm_2k.jpg, dirt_disp_2k.jpg) |
| leafy_grass | texture | https://polyhaven.com/a/leafy_grass | https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/leafy_grass/leafy_grass_diff_2k.jpg | CC0 1.0 | grass around the court | stage.glb (maps derived from leafy_grass_diff_2k.jpg, leafy_grass_nor_gl_2k.jpg, leafy_grass_arm_2k.jpg, leafy_grass_disp_2k.jpg) |
| bark_brown_02 | texture | https://polyhaven.com/a/bark_brown_02 | https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/bark_brown_02/bark_brown_02_diff_2k.jpg | CC0 1.0 | trunks and limbs of the trees | stage.glb (maps derived from bark_brown_02_diff_2k.jpg, bark_brown_02_nor_gl_2k.jpg, bark_brown_02_arm_2k.jpg, bark_brown_02_disp_2k.jpg) |
| weathered_planks | texture | https://polyhaven.com/a/weathered_planks | https://dl.polyhaven.org/file/ph-assets/Textures/jpg/2k/weathered_planks/weathered_planks_diff_2k.jpg | CC0 1.0 | team benches and crates | stage.glb (maps derived from weathered_planks_diff_2k.jpg, weathered_planks_nor_gl_2k.jpg, weathered_planks_arm_2k.jpg, weathered_planks_disp_2k.jpg) |

## Made by the pipeline (no third-party source)

- The court, the three stands, the porticos and the roof, the goals and their nets, the fence, the lamps, the end of the Olympic tribune, the parking building, the benches, the boombox, the bicycles and the trees: procedural geometry (`tools/stage/honor/*.py`), measured on public plans and photographs. No photograph is shipped.
- The mountain with the lit cross and the hotel, the lights of the city and the towers of the baseball stadium: painted by code (`backdrop.py`); only the sky behind them comes from the HDRI above.
- Paint of the court, stains, leaves, twigs, signs, sponsor boards, flyers, graffiti, banner, bibs and the scoreboard: painted by code (`textures.py`, `foliage.py`, `letreros.py`, `tools/stage/signs.py`).
- The stage evokes a real sports court of a university campus in Caracas. No artwork, sculpture, seal or logo of any real institution or team is reproduced, and all the brands and names on the signs are invented.

## Sound

- `amb_honor_noche` and `premio_arco` are built by `tools/audio/ambience_honor.py`: synthesis by code plus the CC0 recordings listed in the credits of the game's audio.

## Fonts

Lettering is rasterised by the pipeline with fonts installed on the build machine and then distorted and weathered: Inter and Inter Display (SIL Open Font License 1.1), Caladea (Apache License 2.0 / SIL OFL 1.1 depending on the packaged version), Carlito (SIL OFL 1.1) and DejaVu Sans (Bitstream Vera / public domain). No font file is shipped.
