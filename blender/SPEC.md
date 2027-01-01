# 3D model standard

Rules that every model of the game follows. The look to aim for is an ocean documentary with a touch of Abzu: correct anatomy, soft shapes, vivid colours.

## Tools
- Blender 5.3.1: `/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --python blender/<file>.py`
- `blender/lib.py` provides `mesh_obj`, `loft`, `tube`, `merge`, `modifier`, `lod`, `bake_ao`, `export`, `preview`, `srgb` and `fbm`.
- `node tools/glbinfo.mjs raw/models/<file>.glb` prints the meshes, triangle counts, bounding boxes and value ranges.
- Test pictures go to `draft/`, which git ignores.
- Every shape is built here. Photographs are only for looking and measuring.

## Coordinates and data
- Game coordinates: +Y up, +Z towards the animal's nose, in metres. `lib.py` converts to Blender by itself. Objects keep no transform (`glbinfo` prints `HAS A TRANSFORM` when one is left).
- `COLOR_0`: rgb = linear surface colour (true albedo, no painted shadows or light), a = AO from `bake_ao`.
- `_MAT` (vec4): x = roughness 0..1, y = translucency 0..1 (thin fins and coral edges high, bodies 0), z and w = motion masks, described below for each model.
- No materials and no animation: all movement comes from the game's shaders.
- Normals point outwards. Thin parts such as fins have two real sides or a little thickness, because the game does not draw back faces.
- Stay within the triangle budget. Vertices belong where the eye looks: head, eyes, fin edges, colour borders. Colour bands must be sharp, so a ring of vertices sits exactly on each border.

## Textures (whale and turtle only)
- Vertex colours are not fine enough up close, so these two have UVs and images. They are exported with `TEXCOORD_0`.
- `raw/models/<animal>_c.jpg`: surface colour (sRGB, no painted shadows). `raw/models/<animal>_n.jpg`: r,g = tangent-space normal (OpenGL, +Y), b = roughness. The game loads them with `flipY = false`, as glTF expects.
- `COLOR_0.a` is still the AO and `COLOR_0.rgb` still holds an approximate colour, used until the image has loaded.
- Turtle 1024 x 1024, whale 2048 x 2048, JPG quality about 88, under 900 KB each.

## Fish (fish.glb)
`<name>_lod0` has 1,800 to 2,400 triangles and `<name>_lod1` 130 to 180. Length = 1, z from -0.5 to 0.5.

snapper (*Lutjanus kasmira*) · chromis (*Chromis viridis*) · sergeant (*Abudefduf vaigiensis*) · barracuda (*Sphyraena qenie*) · batfish (*Platax teira*) · lionfish (*Pterois volitans*) · napoleon (*Cheilinus undulatus*) · angel (*Pomacanthus imperator*, adult) · trigger (*Balistoides conspicillum*) · boxfish (*Ostracion cubicus*, juvenile), and the first ten species in `blender/fish.py`.

## Corals (corals.glb)
- Every variant also has `<name>_<variant>_lod2`: at most 90 triangles, used when the coral is less than about 25 pixels tall. It keeps the outline and the mean colour; thin branches are merged into a few rough solids or sheets, with no holes to see through.
- Species: cabbage (*Turbinaria*) · pillar (*Porites cylindrica*, *Goniopora*) · gorgon (bushy sea rods) · cup (*Tubastraea*, in hidden places) · mushroom (*Fungia*, lying on sand) · xmas (*Spirobranchus*, about 6 cm tall) · vase (vase and elephant ear sponges) · sargas (sargassum, 1.2 m tall at size 1, `_MAT.z` = sway, growing towards the top), and the first seventeen in `blender/corals.py`.

## Large animals (one GLB each, listed in animals.json)
- dolphin (*Stenella longirostris*, 2.0 m, about 9k triangles): `_MAT` as for the whale (z = flippers, signed; w = flukes). The body bends up and down.
- ray (*Taeniura lymma*, 0.75 m with its tail, about 5k): `_MAT.z` = distance to the edge of the disc 0..1, signed by side.
- moray (*Gymnothorax javanicus*, 0.9 m out of its hole, base at z = 0, head towards +Z, about 5k): `_MAT.z` = 0 at the base to 1 at the head, `_MAT.w` = 1 on the lower jaw, so that the game can open the mouth.

## Above the surface (surface.glb, isles.glb; `y = 0` is the waterline)
- `boat`: a wooden dive boat in the style of Nha Trang, about 12 m, bow towards +Z: blue hull, red and gold trim, two painted eyes at the bow, wooden wheelhouse with a roof, rails, tank racks, a dive ladder at the stern, rudder, propeller. The bottom is detailed too, because divers look up at it. About 24k triangles, `boat_lod1` about 3k. `_MAT.w` = 1 on bulbs and windows that light up at night.
- `basket`: a round woven bamboo basket boat, 2 m across, with a paddle. About 3k.
- `buoy`: a round orange and white buoy with a dive flag (red, white diagonal stripe). About 900.
- `tern`: a tern with a 1 m wingspan, `_MAT.z` = signed distance towards the wingtip (the game flaps the wings). About 500.
- `raw/models/surface.json`: `{ "lamps": [[x,y,z],...], "bow": [x,y,z] where the anchor line is tied, "ladder": [x,y,z] }`.
- `isle_0` to `isle_5` (isles.glb): limestone islands like those of Ha Long and Lan Ha bays. Sheer grey-white walls with black and ochre water stains, a notch cut by the tide, dense trees on the tops and ledges. Six clearly different outlines, 25 to 110 m high and 50 to 240 m wide: a tall pointed tower, a ridge of many peaks, tilted slabs, twin rocks, a sea arch, and a low island with a white beach and a row of palms. 12k to 18k triangles each. They are seen from the water, 150 to 600 m away, so the outline against the sky matters most. `_MAT.y` = 1 on trees and 0 on rock, `_MAT.z` = 1 on the wet band near the water. Nothing is kept below y = -3.
