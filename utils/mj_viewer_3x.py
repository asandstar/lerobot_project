import glfw
import mujoco
import numpy as np


class MjViewer3X:
    """
    Standard MuJoCo 3.x Viewer using mjv/mjr API.
    Stable and compatible with all recent MuJoCo versions.
    """

    def __init__(self, model, data, width=1280, height=720):
        self.model = model
        self.data = data

        # 1. Initialize GLFW
        if not glfw.init():
            raise RuntimeError("GLFW initialization failed")

        # 2. Create Window
        self.window = glfw.create_window(width, height, "MuJoCo 3.x Viewer", None, None)
        glfw.make_context_current(self.window)
        glfw.swap_interval(1) # Enable V-Sync

        # 3. Initialize MuJoCo Visualization Structures
        self.cam = mujoco.MjvCamera()
        self.opt = mujoco.MjvOption()
        self.scn = mujoco.MjvScene(model, maxgeom=10000)
        self.con = mujoco.MjrContext(model, mujoco.mjtFontScale.mjFONTSCALE_150)

        # Set default camera
        mujoco.mjv_defaultFreeCamera(model, self.cam)
        self.cam.azimuth = 135
        self.cam.elevation = -35
        
        self.cam.lookat[:] = [0.65, 0, 0.4]
        self.cam.distance = 1.6

        # Mouse Interaction State
        self.last_x = 0
        self.last_y = 0
        self.left_down = False
        self.right_down = False

        # Callbacks
        glfw.set_cursor_pos_callback(self.window, self._cursor_pos)
        glfw.set_mouse_button_callback(self.window, self._mouse_button)
        glfw.set_scroll_callback(self.window, self._scroll)
        glfw.set_key_callback(self.window, self._keyboard)

    # ---------------------------------------------------------
    # Mouse / Keyboard Logic
    # ---------------------------------------------------------
    def _mouse_button(self, window, button, act, mods):
        self.left_down = (button == glfw.MOUSE_BUTTON_LEFT and act == glfw.PRESS)
        self.right_down = (button == glfw.MOUSE_BUTTON_RIGHT and act == glfw.PRESS)
        if act == glfw.PRESS:
            self.last_x, self.last_y = glfw.get_cursor_pos(window)

    def _cursor_pos(self, window, xpos, ypos):
        dx = xpos - self.last_x
        dy = ypos - self.last_y
        self.last_x = xpos
        self.last_y = ypos

        # Manual Camera Control
        if self.left_down:
            # Rotate
            self.cam.azimuth += dx * 0.2
            self.cam.elevation += dy * 0.2
        if self.right_down:
            # Pan (Simple approximation)
            self.cam.lookat[0] += -dy * 0.01
            self.cam.lookat[1] += dx * 0.01

    def _scroll(self, window, xoff, yoff):
        self.cam.distance -= yoff * 0.1
        if self.cam.distance < 0.1: self.cam.distance = 0.1

    def _keyboard(self, window, key, scancode, act, mods):
        if act == glfw.PRESS and key == glfw.KEY_ESCAPE:
            glfw.set_window_should_close(self.window, True)

    # ---------------------------------------------------------
    # Render Loop
    # ---------------------------------------------------------
    def render(self):
        if glfw.window_should_close(self.window):
            return False

        # 1. Get viewport size
        width, height = glfw.get_framebuffer_size(self.window)
        viewport = mujoco.MjrRect(0, 0, width, height)

        # 2. Update Scene (Geometries, Lights, Camera)
        mujoco.mjv_updateScene(
            self.model, self.data, self.opt, None, self.cam,
            mujoco.mjtCatBit.mjCAT_ALL.value, self.scn
        )

        # 3. Render Scene to Context
        mujoco.mjr_render(viewport, self.scn, self.con)

        # 4. Swap OpenGL Buffers
        glfw.swap_buffers(self.window)
        glfw.poll_events()
        
        return True

    def close(self):
        # mujoco.mjr_freeContext(self.con)
        glfw.terminate()