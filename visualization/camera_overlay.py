import cv2
import numpy as np


class CameraOverlay:

    def __init__(
        self,
        color_mode="depth",
        max_distance=60.0,
        radius=2
    ):

        if color_mode not in (
            "depth", "distance", "intensity"
        ):
            raise ValueError("Invalid color mode")

        if max_distance <= 0 or radius < 1:
            raise ValueError("Invalid rendering parameters")

        self.color_mode = color_mode
        self.max_distance = max_distance
        self.radius = radius

        self.offsets = self.create_circle_offsets(radius)

    @staticmethod
    def create_circle_offsets(radius):

        size = 2 * radius + 1

        mask = np.zeros(
            (size, size),
            dtype=np.uint8
        )

        cv2.circle(
            mask,
            (radius, radius),
            radius,
            255,
            thickness=-1,
            lineType=cv2.LINE_8
        )

        y, x = np.nonzero(mask)

        offsets = np.column_stack([
            x - radius,
            y - radius
        ])

        return offsets.astype(np.int32)

    def get_colors(self, result):

        if len(result) == 0:
            return np.empty((0, 3), dtype=np.uint8)

        if self.color_mode == "depth":

            values = (
                result.depth / self.max_distance
            )

        elif self.color_mode == "distance":

            values = (
                result.distance / self.max_distance
            )

        else:

            values = result.intensity / 255.0

        values = np.nan_to_num(
            values,
            nan=0.0,
            posinf=1.0,
            neginf=0.0
        )

        values = np.clip(values, 0.0, 1.0)

        color_indices = (
            (1.0 - values) * 255
        ).astype(np.uint8)

        colors = cv2.applyColorMap(
            color_indices.reshape(-1, 1),
            cv2.COLORMAP_TURBO
        )

        return colors.reshape(-1, 3)

    def draw_reference(self, image, result):

        output = image.copy()

        if len(result) == 0:
            return output

        colors = self.get_colors(result)

        pixels = result.pixels.astype(np.int32)

        order = np.argsort(result.depth)[::-1]

        for i in order:

            u, v = pixels[i]

            color = tuple(
                int(c) for c in colors[i]
            )

            cv2.circle(
                output,
                (int(u), int(v)),
                self.radius,
                color,
                thickness=-1,
                lineType=cv2.LINE_8
            )

        return output

    def draw(self, image, result):

        output = image.copy()

        if len(result) == 0:
            return output

        height, width = output.shape[:2]

        colors = self.get_colors(result)

        pixels = result.pixels.astype(np.int32)

        # Preserve the original drawing order.
        # Far points first, near points last.

        order = np.argsort(result.depth)[::-1]

        pixels = pixels[order]
        colors = colors[order]

        n_points = len(pixels)
        n_offsets = len(self.offsets)

        # Expand every point into a circular mask.
        #
        # pixels:  (N, 2)
        # offsets: (M, 2)
        # expanded: (N, M, 2)

        expanded = (
            pixels[:, None, :]
            + self.offsets[None, :, :]
        )

        expanded = expanded.reshape(-1, 2)

        owners = np.repeat(
            np.arange(n_points, dtype=np.int32),
            n_offsets
        )

        u = expanded[:, 0]
        v = expanded[:, 1]

        # Remove pixels outside the image.

        valid = (
            (u >= 0)
            & (u < width)
            & (v >= 0)
            & (v < height)
        )

        u = u[valid]
        v = v[valid]
        owners = owners[valid]

        if len(u) == 0:
            return output

        # Convert 2D pixel coordinates into
        # linear image indices.

        linear = v * width + u

        # The last occurrence of a pixel belongs
        # to the nearest point in drawing order.
        #
        # Reverse the array and retain the first
        # occurrence of every unique pixel.

        unique_pixels, first = np.unique(
            linear[::-1],
            return_index=True
        )

        selected_owners = owners[::-1][first]

        # Write all selected pixels simultaneously.

        output.reshape(-1, 3)[unique_pixels] = (
            colors[selected_owners]
        )

        return output

    def draw_information(self, image, lines):

        output = image

        for i, line in enumerate(lines):

            position = (20, 35 + i * 30)

            cv2.putText(
                output,
                line,
                position,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 0, 0),
                4,
                cv2.LINE_AA
            )

            cv2.putText(
                output,
                line,
                position,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (255, 255, 255),
                1,
                cv2.LINE_AA
            )

        return output
