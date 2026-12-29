"""Headless MuJoCo 4.2 Filament rendering of a calibrated DROID pair."""

import numpy as np
from droid_sim import HEIGHT, WIDTH
from mujoco import mjrf
from mujoco.rendering.filament.model_scene import ModelScene


class Filament:
    """Reuse one Vulkan context and two RGB targets across a batch of scenes."""

    def __init__(self, scale=1):
        self.ctx = mjrf.Context(
            mjrf.ContextConfig(graphics_api=mjrf.GraphicsApi.GRAPHICS_API_VULKAN)
        )
        self.reads = []
        self.targets = []
        self.images = []
        self.viewport = mjrf.Rect(width=WIDTH * scale, height=HEIGHT * scale)
        for _ in range(2):
            target = self.ctx.create_render_target(
                mjrf.RenderTargetConfig(color_format=mjrf.PixelFormat.PIXEL_FORMAT_RGB8)
            )
            target.resize(WIDTH * scale, HEIGHT * scale)
            self.targets.append(target)
            image = np.empty((HEIGHT * scale, WIDTH * scale, 3), np.uint8)
            read = mjrf.ReadRequest(target=target)
            read.set_buffer(image)
            self.images.append(image)
            self.reads.append(read)

    def scene(self, model):
        return ModelScene(self.ctx, model)

    def views(self, scene, data, rig):
        scene.update(data)
        flange = data.site("attachment_site")
        lenses = [
            (rig.zed2, np.zeros(3), np.eye(3)),
            (rig.mini, flange.xpos, flange.xmat.reshape(3, 3)),
        ]
        requests = []
        for read, (lens, parent, orientation) in zip(self.reads, lenses, strict=True):
            pos, rot = lens.pose(parent, orientation)
            fx, fy, cx, cy = lens.k
            near = 0.01
            camera = mjrf.Camera(
                pos=pos,
                forward=rot[:, 2],
                up=-rot[:, 1],
                frustum_near=near,
                frustum_far=10,
                frustum_center=(WIDTH / 2 - cx) * near / fx,
                frustum_width=WIDTH * near / (2 * fx),
                frustum_top=cy * near / fy,
                frustum_bottom=(cy - HEIGHT) * near / fy,
            )
            requests.append(
                mjrf.RenderRequest(
                    scene=scene.scene,
                    target=read.target,
                    camera=camera,
                    viewport=self.viewport,
                    shadows=True,
                    post_processing=True,
                    skybox=True,
                    haze=False,
                    headlight=False,
                )
            )
        for request, read in zip(requests, self.reads, strict=True):
            self.ctx.wait_for_frame(self.ctx.render([request], [read]))
        return tuple(im.copy() for im in self.images)
