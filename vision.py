"""Small, dependency-injected video-frame annotation helpers."""


def annotate_detection_label(frame, tag, warning_tags, cv2_module):
    """Draw the classification label and return the frame for downstream encoding."""
    label = "Arms Detected" if tag in warning_tags else "NO Arms Detected"
    return cv2_module.putText(
        frame,
        label,
        (50, 50),
        cv2_module.FONT_HERSHEY_SIMPLEX,
        1,
        (255, 0, 0),
        2,
        cv2_module.LINE_AA,
    )
