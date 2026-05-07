# test_realsense_all_detect_and_view.py
# 감지된 모든 RealSense 카메라를 각각 cv2.imshow()로 표시

import pyrealsense2 as rs
import numpy as np
import cv2


def main():
    ctx = rs.context()
    devices = ctx.query_devices()

    print("=" * 60)
    print("Detected RealSense devices:", len(devices))

    if len(devices) == 0:
        print(":x: No RealSense camera detected.")
        return

    serials = []

    for i, dev in enumerate(devices):
        name = dev.get_info(rs.camera_info.name)
        serial = dev.get_info(rs.camera_info.serial_number)
        fw = dev.get_info(rs.camera_info.firmware_version)

        print(f"[{i}] Name   : {name}")
        print(f"[{i}] Serial : {serial}")
        print(f"[{i}] FW     : {fw}")
        print("-" * 60)

        serials.append(serial)

    # 각 카메라별 pipeline 생성
    pipelines = []

    for i, serial in enumerate(serials):
        pipe = rs.pipeline()
        config = rs.config()

        config.enable_device(serial)
        config.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)

        pipe.start(config)
        pipelines.append((pipe, serial))

    print(":white_check_mark: All camera streams started")
    print("Press q to quit")

    try:
        while True:
            for idx, (pipe, serial) in enumerate(pipelines):
                frames = pipe.wait_for_frames()
                color_frame = frames.get_color_frame()

                if not color_frame:
                    continue

                img = np.asanyarray(color_frame.get_data())

                cv2.imshow(f"Camera {idx} | {serial}", img)

            if cv2.waitKey(1) & 0xFF == ord('q'):
                break

    finally:
        for pipe, _ in pipelines:
            pipe.stop()

        cv2.destroyAllWindows()
        print("All cameras stopped")


if __name__ == "__main__":
    main()