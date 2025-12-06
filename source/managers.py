import time
import cv2
import numpy as np
class CaptureManager(object):
    def __init__(self, capture, previewWindowManager = None):
        self.capture = capture
        self._enteredFrame = False
        self.previewWindowManager = previewWindowManager
        self._frame = None
        self.channel = 0
        self.framesElapsed = 0
        self.startTime = 0
        self.fpsEstimate = 0
        self._imageFilename = None
        self.show_fps = True

    @property
    def frame(self):
        if self._enteredFrame and self._frame is None:
            _, self._frame = self.capture.retrieve(
                self._frame, self.channel
            )
        return self._frame

    def enterFrame(self):

        assert not self._enteredFrame, \
        'previous enterFrame() had no matching exitFrame()'

        if self.capture is not None:
            self._enteredFrame = self.capture.grab()

    def exitFrame(self):

        if self.frame is None:
            self._enteredFrame = False
            return

        if self.framesElapsed == 0:
            self.startTime = time.perf_counter()
        else:
            timeElapsed = time.perf_counter() - self.startTime
            self.fpsEstimate = self.framesElapsed / timeElapsed
        self.framesElapsed += 1

        if self.show_fps and self.fps is not None:
            cv2.putText(
                self._frame,  # frame
                f"FPS: {self.fps:.1f}",  # text
                (10, 30),  #  (x, y) in pixels
                cv2.FONT_HERSHEY_SIMPLEX,  # font
                1,  # fontscale
                (0, 255, 0),  # color (B, G, R)
                2,  # thickness
                cv2.LINE_AA  # line type
            )

        if self.previewWindowManager is not None:
            self.previewWindowManager.show(self._frame)

        if self.isWritingImage: # later comment to avoid double job
            pass
            # cv2.imwrite(self._imageFilename.replace(".", "2."), ORB_image)
            # self._imageFilename = None

        self._frame = None
        self._enteredFrame = False

    @property
    def isWritingImage(self):
        return self._imageFilename is not None

    def writeImage(self, filename):
        self._imageFilename = filename

    @property
    def fps(self):
        if self.framesElapsed < 20:
            fps = self.capture.get(cv2.CAP_PROP_FPS)
        else:
            fps = self.fpsEstimate
        return fps

class WindowManager(object):

    def __init__(self, windowName, keypressCallback = None):
        self.keypressCallback = keypressCallback
        self.windowName = windowName
        self._isWindowCreated = False

    @property
    def isWindowCreated(self):
        return self._isWindowCreated

    def createWindow(self):
        cv2.namedWindow(self.windowName)
        self._isWindowCreated = True

    def destroyWindow(self):
        cv2.destroyWindow(self.windowName)
        self._isWindowCreated = False

    def processEvents(self):
        keycode = cv2.waitKey(1)
        if self.keypressCallback is not None and keycode != -1:
            self.keypressCallback(keycode)
    def show(self, frame):
        cv2.imshow(self.windowName, frame)