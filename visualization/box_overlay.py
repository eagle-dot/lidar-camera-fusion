import cv2
import numpy as np


class BoxOverlay:

    def __init__(
        self,
        color=(0, 255, 0),
        thickness=2,
        draw_2d=True,
        draw_labels=True
    ):

        self.color = color

        self.thickness = thickness

        self.draw_2d = draw_2d

        self.draw_labels = draw_labels

    def draw_box(
        self,
        image,
        box,
        result,
        object_id=None
    ):

        if not result.valid:

            return image

        # Draw visible 3D wireframe edges.

        for segment in result.segments_image:

            a = tuple(
                segment[0].astype(int)
            )

            b = tuple(
                segment[1].astype(int)
            )

            cv2.line(

                image,

                a,

                b,

                self.color,

                self.thickness,

                cv2.LINE_AA
            )

        x1, y1, x2, y2 = (

            np.rint(
                result.bbox_xyxy
            ).astype(int)
        )

        # Optional 2D enclosing rectangle.

        if self.draw_2d:

            cv2.rectangle(

                image,

                (x1, y1),

                (x2, y2),

                (0, 180, 255),

                1,

                cv2.LINE_AA
            )

        if self.draw_labels:

            label = (
                f"{box.distance:.1f}m "
                f"N={box.num_points}"
            )

            if object_id is not None:

                label = (
                    f"#{object_id} " + label
                )

            position = (
                x1,
                max(20, y1 - 8)
            )

            cv2.putText(

                image,

                label,

                position,

                cv2.FONT_HERSHEY_SIMPLEX,

                0.5,

                (0, 0, 0),

                3,

                cv2.LINE_AA
            )

            cv2.putText(

                image,

                label,

                position,

                cv2.FONT_HERSHEY_SIMPLEX,

                0.5,

                self.color,

                1,

                cv2.LINE_AA
            )

        return image

    def draw(
        self,
        image,
        boxes,
        results
    ):

        if len(boxes) != len(results):

            raise ValueError(
                "Box/result count mismatch"
            )

        output = image.copy()

        for i, (box, result) in enumerate(
            zip(boxes, results)
        ):

            self.draw_box(

                output,

                box,

                result,

                object_id=i
            )

        return output
