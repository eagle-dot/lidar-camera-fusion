import time
from types import SimpleNamespace

import cv2
import numpy as np

from visualization.camera_overlay import CameraOverlay


class TestProjectionResult(SimpleNamespace):

    def __len__(self):
        return len(self.pixels)


def create_test_data(n_points=3000):

    rng = np.random.default_rng(42)

    width = 1600
    height = 900

    image = rng.integers(
        0, 256,
        size=(height, width, 3),
        dtype=np.uint8
    )

    pixels = rng.uniform(
        low=[0, 0],
        high=[width, height],
        size=(n_points, 2)
    )

    depth = rng.uniform(
        1.0, 60.0,
        size=n_points
    )

    distance = depth + rng.uniform(
        0.0, 5.0,
        size=n_points
    )

    intensity = rng.uniform(
        0, 255,
        size=n_points
    )

    # Explicitly test overlapping points.

    pixels[0] = [800, 450]
    pixels[1] = [800, 450]

    depth[0] = 40.0
    depth[1] = 10.0

    # Explicitly test image boundaries.

    pixels[2] = [0, 0]
    pixels[3] = [1599, 899]
    pixels[4] = [0, 899]
    pixels[5] = [1599, 0]

    # Equal-depth overlap.

    pixels[6] = [400, 300]
    pixels[7] = [401, 300]

    depth[6] = 20.0
    depth[7] = 20.0

    result = TestProjectionResult(
        pixels=pixels,
        depth=depth,
        distance=distance,
        intensity=intensity
    )

    return image, result


def test_correctness(image, result):

    for mode in ["depth", "distance", "intensity"]:

        for radius in [1, 2, 3, 4]:

            overlay = CameraOverlay(
                color_mode=mode,
                radius=radius
            )

            reference = overlay.draw_reference(
                image, result
            )

            optimized = overlay.draw(
                image, result
            )

            different = np.count_nonzero(
                np.any(
                    reference != optimized,
                    axis=2
                )
            )

            print(
                f"Mode={mode:9s} "
                f"Radius={radius} "
                f"Different pixels={different}"
            )

            assert different == 0

    empty = TestProjectionResult(
        pixels=np.empty((0, 2))
    )

    overlay = CameraOverlay()

    assert np.array_equal(
        overlay.draw(image, empty),
        image
    )

    print("Empty point cloud: PASS")
    print("Rendering correctness: PASS")


def benchmark(function, image, result, iterations=100):

    for _ in range(10):
        function(image, result)

    timings = []

    for _ in range(iterations):

        start = time.perf_counter()

        function(image, result)

        elapsed = (
            time.perf_counter() - start
        ) * 1000.0

        timings.append(elapsed)

    return np.array(timings)


def main():

    cv2.setNumThreads(4)

    image, result = create_test_data()

    test_correctness(image, result)

    overlay = CameraOverlay(radius=2)

    reference = benchmark(
        overlay.draw_reference,
        image,
        result
    )

    optimized = benchmark(
        overlay.draw,
        image,
        result
    )

    print()
    print("=== Rendering benchmark ===")
    print("Points:", len(result))
    print("Iterations:", len(reference))

    print(
        f"Reference mean: "
        f"{np.mean(reference):.3f} ms"
    )

    print(
        f"Reference P95: "
        f"{np.percentile(reference, 95):.3f} ms"
    )

    print(
        f"Optimized mean: "
        f"{np.mean(optimized):.3f} ms"
    )

    print(
        f"Optimized P95: "
        f"{np.percentile(optimized, 95):.3f} ms"
    )

    print(
        f"Speedup: "
        f"{np.mean(reference) / np.mean(optimized):.2f}x"
    )


if __name__ == "__main__":
    main()
