# No Distant Horizons programs

A test fixture for far terrain with a shader pack (spec 2.7): only `gbuffers_terrain`, writing blue (0, 0, 1, 1) to
`colortex0`, `#version 120`; no `dh_*` program. With the far view on, the far terrain is drawn by
`gbuffers_terrain`, so it is blue like the near terrain. `horizon-shaders`' `fixture_packs_load_in_dh_and_terrain_modes`
loads it from disk and expects far mode `Terrain`.
