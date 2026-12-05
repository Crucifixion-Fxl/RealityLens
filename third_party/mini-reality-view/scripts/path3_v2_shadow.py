"""One directional caster depth map and chase-aligned neutral ground receiver."""
import math

import numpy as np

from path3_mesh_control import H, W, ground_card

RESOLUTION = 2048
SPAN = 96  # Covers the near 60 m ground, plus a margin for offscreen casters.
NEAR_GROUND = 60
DEPTH_RANGE = 200

RECEIVER = """#version 150
    uniform mat4 p3d_ModelViewProjectionMatrix;
    uniform mat4 p3d_ModelMatrix;
    in vec4 p3d_Vertex;
    out vec3 ground;
    void main() {
        gl_Position = p3d_ModelViewProjectionMatrix * p3d_Vertex;
        ground = (p3d_ModelMatrix * p3d_Vertex).xyz;
    }
    """, """#version 150
    uniform mat4 world_to_light;
    uniform sampler2D shadow_depth;
    uniform float ambient;
    uniform float direct;
    uniform float ground_range;
    in vec3 ground;
    out vec4 color;
    void main() {
        color = vec4(1);
        if (length(ground.xy) > ground_range) return;
        vec3 projected = (world_to_light * vec4(ground, 1)).xyz * 0.5 + 0.5;
        if (any(lessThanEqual(projected, vec3(0))) ||
            any(greaterThanEqual(projected, vec3(1)))) return;
        float visibility = 0.0;
        vec2 texel = 1.0 / vec2(textureSize(shadow_depth, 0));
        for (int y = -1; y <= 1; ++y)
            for (int x = -1; x <= 1; ++x) {
                float depth = texture(shadow_depth, projected.xy + vec2(x, y) * texel).r;
                visibility += float(projected.z - 0.00010 <= depth);
            }
        float ratio = (ambient + visibility / 9.0 * direct) / (ambient + direct);
        color = vec4(ratio, ratio, ratio, 1);
    }
    """


class ShadowPass:
    def __init__(self, engine, chase, scale, sun_direction, *, native=False):
        from panda3d.core import (BitMask32, Camera, FrameBufferProperties, GraphicsOutput,
                                  OrthographicLens, PandaNode, RenderState, Shader, ShaderAttrib, Texture)

        self.world = engine.render
        self.caster_mask = BitMask32.bit(21)
        self.world.hide(self.caster_mask)
        self.light_direction = sun_direction
        self.scale = scale

        props = FrameBufferProperties()
        props.setRgbColor(True)
        props.setDepthBits(24)
        depth_buffer = engine.win.makeTextureBuffer("directional depth", RESOLUTION, RESOLUTION, fbp=props)
        depth_buffer.setSort(-100)
        depth_buffer.setClearDepth(1)
        depth_buffer.setClearDepthActive(True)
        depth = Texture("caster depth")
        depth.setFormat(Texture.F_depth_component24)
        depth.setMinfilter(Texture.FT_nearest)
        depth.setMagfilter(Texture.FT_nearest)
        depth.setWrapU(Texture.WM_clamp)
        depth.setWrapV(Texture.WM_clamp)
        depth_buffer.addRenderTexture(depth, GraphicsOutput.RTMBindOrCopy, GraphicsOutput.RTPDepth)
        self.depth = depth
        self.lens = OrthographicLens()
        self.lens.setFilmSize(SPAN, SPAN)
        self.lens.setNearFar(1, DEPTH_RANGE + 1)
        light = Camera("directional caster camera", self.lens)
        light.setScene(self.world)
        light.setCameraMask(self.caster_mask)
        light.setInitialState(RenderState.make(ShaderAttrib.makeOff(), 1000))
        self.light_view = self.world.attachNewNode(light)
        depth_buffer.makeDisplayRegion().setCamera(self.light_view)

        self.receiver = None
        if native:
            return
        receiver_scene = self.world.attachNewNode("isolated receiver")
        receiver_mask = BitMask32.bit(22)
        receiver_scene.hide(PandaNode.getAllCameraMask() ^ receiver_mask)
        self.receiver = ground_card(receiver_scene, "neutral ground", NEAR_GROUND, 0)
        self.receiver.setShader(Shader.make(Shader.SL_GLSL, vertex=RECEIVER[0], fragment=RECEIVER[1]))
        self.receiver.setShaderInput("shadow_depth", depth)
        self.receiver.setShaderInput("ground_range", float(NEAR_GROUND))
        # MetaDrive's ambient 0.25 and directional 1.0, projected onto the ground normal.
        self.receiver.setShaderInput("ambient", .25)
        self.receiver.setShaderInput("direct", self.light_direction[2] / math.hypot(*self.light_direction))
        self.ratio = Texture("linear shadow ratio")
        receiver_buffer = engine.win.makeTextureBuffer(
            "chase ground receiver", W * scale, H * scale, self.ratio, to_ram=True, fbp=props)
        receiver_buffer.setSort(-90)
        receiver_buffer.setClearColor((1, 1, 1, 1))
        receiver_buffer.setClearColorActive(True)
        receiver_buffer.setClearDepthActive(True)
        view = Camera("receiver camera", chase.lens)
        view.setScene(receiver_scene)
        view.setCameraMask(receiver_mask)
        receiver_buffer.makeDisplayRegion().setCamera(chase.cam.attachNewNode(view))

    def caster(self, root):
        root.showThrough(self.caster_mask)

    def aim(self, heading):
        from panda3d.core import Point3, Vec3

        x, y, z = self.light_direction
        c, s = math.cos(heading), math.sin(heading)
        sun = Vec3(c * x + s * y, -s * x + c * y, z)
        sun.normalize()
        target = Point3(0, 20, 0)
        self.light_view.setPos(target + sun * 100)
        self.light_view.lookAt(target)
        # Align the orthographic grid in light space to integer texels.
        anchor = self.light_view.getRelativePoint(self.world, Point3(0, 0, 0))
        step = SPAN / RESOLUTION
        shift = Vec3(anchor.x - round(anchor.x / step) * step, 0,
                     anchor.z - round(anchor.z / step) * step)
        self.light_view.setPos(self.light_view, shift)
        world_to_light = self.world.getMat(self.light_view) * self.lens.getProjectionMat()
        if self.receiver is not None:
            self.receiver.setShaderInput("world_to_light", world_to_light)
        return world_to_light, sun

    def resolved_ratio(self):
        scale = self.scale
        samples = np.frombuffer(self.ratio.getRamImageAs("R"), dtype=np.uint8).reshape(H * scale, W * scale)[::-1]
        totals = samples.reshape(H, scale, W, scale).sum(axis=(1, 3), dtype=np.uint16)
        ratio = ((totals.astype(np.uint32) * 257 + scale ** 2 // 2) // scale ** 2).astype(np.uint16)
        return ratio
