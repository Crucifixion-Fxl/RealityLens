"""MetaDrive asphalt, road paint and grass with the same directional shadow depth."""
import numpy as np

SHADOW = """
uniform mat4 world_to_light;
uniform sampler2D shadow_depth;
uniform vec3 sun_world;
float visibility(vec3 world) {
    if (length(world.xy) > 64.0) return 1.0;
    vec3 q = (world_to_light * vec4(world, 1)).xyz * .5 + .5;
    if (any(lessThanEqual(q, vec3(0))) || any(greaterThanEqual(q, vec3(1)))) return 1.0;
    vec2 texel = 1.0 / vec2(textureSize(shadow_depth, 0));
    float lit = 0.0;
    for (int y = -1; y <= 1; ++y)
        for (int x = -1; x <= 1; ++x)
            lit += step(q.z - .00010, texture(shadow_depth, q.xy + texel * vec2(x, y)).r);
    return lit / 9.0;
}
"""

VERTEX = """#version 330
uniform mat4 p3d_ModelViewProjectionMatrix;
uniform mat4 p3d_ModelMatrix;
in vec4 p3d_Vertex;
in vec2 p3d_MultiTexCoord0;
out vec3 world;
out vec2 material_uv;
void main() {
    gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
    world = (p3d_ModelMatrix * p3d_Vertex).xyz;
    material_uv = p3d_MultiTexCoord0;
}
"""

FRAGMENT = "#version 330\n" + SHADOW + """
uniform sampler2D asphalt;
uniform sampler2D bump;
uniform sampler2D rough;
uniform sampler2D zebra;
uniform sampler2D grass;
uniform sampler2D grass_bump;
uniform float grass_repeat;
uniform float terrain_size;
uniform float tile_size;
uniform vec3 eye;
uniform int material;
in vec3 world;
in vec2 material_uv;
out vec4 color;

void main() {
    vec2 uv = (world.xy + terrain_size * .5) / tile_size;
    vec3 base = texture(asphalt, uv).rgb;
    if (material == 1) base = vec3(1);
    if (material == 2) base = vec3(1, .784, 0);
    if (material == 3) base = texture(zebra, material_uv / tile_size).rgb;
    vec3 n = normalize(texture(bump, uv).rgb * 2 - 1);
    float r = texture(rough, uv).r;
    vec3 half_angle = normalize(sun_world + normalize(eye - world));
    float specular = .035 * (1-r) * pow(max(dot(n, half_angle), 0), mix(12, 3, r));
    float shadow = visibility(world);
    vec3 ambient = vec3(.32, .32, .35);
    float irradiance = max(dot(n, sun_world), 0) * sun_world.z;
    vec3 rgb = base * (ambient + irradiance * shadow) + specular * shadow;
    float far_edge = smoothstep(31., 46., max(abs(world.x), abs(world.y)));
    if (far_edge > 0) {
        vec2 guv = (world.xy / terrain_size + .5) * grass_repeat;
        vec3 gn = normalize(texture(grass_bump, guv).rgb * 2 - 1);
        vec3 ground = texture(grass, guv).rgb *
            (ambient + max(dot(gn, sun_world), 0) * sun_world.z * shadow);
        rgb = mix(rgb, ground, far_edge);
    }
    color = vec4(rgb, 1);
}
"""


def terrain_shadows(terrain):
    from pathlib import Path
    from metadrive.engine.asset_loader import AssetLoader
    from panda3d.core import Shader

    vertex = Path(AssetLoader.file_path("../shaders", "terrain.vert.glsl")).read_text()
    frag = Path(AssetLoader.file_path("../shaders", "terrain.frag.glsl")).read_text()
    assert frag.count("    if (!use_pssm) {") == 1 and frag.count("  if (use_pssm) {") == 1
    frag = frag.replace("out vec4 color;", "out vec4 color;\n" + SHADOW)
    frag = frag.replace("    if (!use_pssm) {", "    if (false) {")
    frag = frag.replace("  if (use_pssm) {", "  if (false) {")
    frag = frag.replace("vec3 light_dir = normalize(light_direction);", "vec3 light_dir = sun_world;")
    frag = frag.replace("  shading += vec3(0.07,", "  shading *= visibility(vtx_pos);\n  shading += vec3(0.07,")
    terrain._mesh_terrain.setShader(Shader.make(Shader.SL_GLSL, vertex, frag), 100)
    return terrain._mesh_terrain


def setup(engine, chassis, chase_position):
    from panda3d.core import Shader, Texture, Vec3

    terrain = engine.terrain
    shader = Shader.make(Shader.SL_GLSL, vertex=VERTEX, fragment=FRAGMENT)
    root = engine.render.attachNewNode("Metric road materials")
    root.setShader(shader)
    for name, tex in (("asphalt", terrain.road_texture), ("bump", terrain.road_texture_normal),
                      ("rough", terrain.road_texture_rough), ("zebra", terrain.crosswalk_tex),
                      ("grass", terrain.grass_tex), ("grass_bump", terrain.grass_normal)):
        if not tex.hasRamMipmapImage(1):
            tex.generateRamMipmapImages()
        tex.setMinfilter(Texture.FT_linear_mipmap_linear)
        tex.setMagfilter(Texture.FT_linear)
        root.setShaderInput(name, tex)
    root.setShaderInput("terrain_size", float(terrain._terrain_size))
    root.setShaderInput("grass_repeat", float(terrain.grass_tex_ratio * 4))
    root.setShaderInput("tile_size", float(terrain._terrain_size / 128))
    root.setShaderInput("eye", Vec3(*chase_position) + chassis.getPos())
    return root, terrain_shadows(terrain)


def geometry(root, roads, paint):
    import mapbox_earcut
    from panda3d.core import (Geom, GeomNode, GeomTriangles, GeomVertexData, GeomVertexFormat,
                             GeomVertexWriter)

    frame = root.attachNewNode("Current tick")
    for material, z, entries in (
        (0, .006, [(poly, None) for poly in roads]),
        (1, .018, [(poly, axis) for poly, kind, axis in paint if kind == "white"]),
        (2, .018, [(poly, axis) for poly, kind, axis in paint if kind == "yellow"]),
        (3, .013, [(poly, axis) for poly, kind, axis in paint if kind == "zebra"]),
    ):
        if not entries:
            continue
        vertices = GeomVertexData("Metric world vertices", GeomVertexFormat.getV3t2(), Geom.UH_static)
        position, texcoord = GeomVertexWriter(vertices, "vertex"), GeomVertexWriter(vertices, "texcoord")
        primitive = GeomTriangles(Geom.UH_static)
        offset = 0
        for polygon, axis in entries:
            rings = [np.asarray(ring.coords)[:-1] for ring in (polygon.exterior, *polygon.interiors)]
            rings = [pts[np.any(pts != np.roll(pts, 1, axis=0), axis=1)] for pts in rings]
            rings = [pts for pts in rings if len(pts) >= 3]
            if not rings:
                continue
            coords = np.concatenate(rings)
            ends = np.cumsum([len(pts) for pts in rings], dtype=np.uint32)
            indices = mapbox_earcut.triangulate_float64(coords, ends).reshape(-1, 3)
            if not len(indices):
                continue
            if axis is None:
                uv = np.zeros_like(coords)
            else:
                along = coords @ axis
                across = coords @ np.array([-axis[1], axis[0]])
                uv = np.column_stack((across, along))
            for (x, y), (u, v) in zip(coords, uv, strict=True):
                position.addData3f(-y, x, z)
                texcoord.addData2f(u, v)
            for a, b, c in indices + offset:
                primitive.addVertices(int(a), int(b), int(c))
            offset += len(coords)
        if offset:
            geom = Geom(vertices)
            geom.addPrimitive(primitive)
            node = GeomNode(f"Ground material {material}")
            node.addGeom(geom)
            part = frame.attachNewNode(node)
            part.setShaderInput("material", material)
            part.setTwoSided(True)
    return frame
