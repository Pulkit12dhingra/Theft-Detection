import unittest

from vision import annotate_detection_label


class FakeCV2:
    FONT_HERSHEY_SIMPLEX = 0
    LINE_AA = 16

    def __init__(self):
        self.calls = []
        self.annotated_frame = object()

    def putText(self, *args):
        self.calls.append(args)
        return self.annotated_frame


class AnnotateDetectionLabelTests(unittest.TestCase):
    def test_warning_label_returns_annotated_frame(self):
        cv2 = FakeCV2()
        frame = object()

        result = annotate_detection_label(frame, "knife", ["knife"], cv2)

        self.assertIs(result, cv2.annotated_frame)
        self.assertEqual(cv2.calls[0][1], "Arms Detected")
        self.assertIs(cv2.calls[0][0], frame)

    def test_safe_label_returns_annotated_frame(self):
        cv2 = FakeCV2()
        frame = object()

        result = annotate_detection_label(frame, "bottle", ["knife"], cv2)

        self.assertIs(result, cv2.annotated_frame)
        self.assertEqual(cv2.calls[0][1], "NO Arms Detected")
        self.assertIs(cv2.calls[0][0], frame)


if __name__ == "__main__":
    unittest.main()
