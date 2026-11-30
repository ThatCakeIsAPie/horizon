# Distant Horizons: known colours

A test fixture for far terrain with a shader pack (spec 2.7), written for Horizon from the public Distant Horizons
interface of the pack format; not a look and not offered to players. `dh_terrain` writes magenta (1, 0, 1, 1) and
`gbuffers_terrain` green (0, 1, 0, 1), both to `colortex0`, `#version 120`. With the far view on, far terrain must
be magenta and near terrain green; the far terrain is never black. `horizon-shaders`' `fixture_packs_load_in_dh_and_terrain_modes`
loads it from disk and expects far mode `Dh`.
