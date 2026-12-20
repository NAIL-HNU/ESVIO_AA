# ESVIO_AA (ICRA 2024, "IMU-Aided Event-based Stereo Visual Odometry") -- ROS 1 Noetic catkin
# workspace with esvio_image_representation (time surface + AA map) and esvo_core
# (esvo2_Mapping + esvo_Tracking). CPU only.
#
# Build (from the repo root; at most 3 parallel compile jobs):
#   docker build --progress=plain -t osrr/nail-hnu__esvio_aa:demo .
#
# Demo: runs the full system headless (no rqt/rviz) on the authors' repacked DSEC
# zurich_city_04_a bag (zurich_city_04_a_imu.bag, 8.3 GB, Google Drive link in README.md),
# saves the trajectory and evaluates ATE/RPE against the bundled ground truth
# (trajectory/04a/stamped_groundtruth_alignment.txt). Prints "[demo] RESULT: PASS|FAIL".
#   docker run --rm --name osrr_esvio_aa --cpus=3 -e NVIDIA_VISIBLE_DEVICES=void \
#       -v <data>:/data:ro -v <out>:/out -e OUT_DIR=/out osrr/nail-hnu__esvio_aa:demo
#   env: BAG=/data/zurich_city_04_a_imu.bag  OUT_DIR=/out (default: a mktemp dir)
#        PLAY_RATE=0.05 (upstream DSEC launch uses 0.2; with --cpus=3 rates 0.2 and 0.1 lose
#        tracking and crash esvo_Tracking, see the replication log; ~12 min at 0.05)
#        SYNC_RATE (default 100 * PLAY_RATE: /sync is published on wall time, so it must
#        follow the playback rate to give one time surface per 10 ms of bag time, as upstream
#        does with 20 Hz at 0.2x)
#        ATE_PASS_M=2.0 (PASS threshold on aligned ATE RMSE [m]; paper 1.05, ESVO 3.71)
#
# Interactive shell:
#   docker run --rm -it osrr/nail-hnu__esvio_aa:demo bash

FROM ros:noetic-ros-base-focal

ENV DEBIAN_FRONTEND=noninteractive
SHELL ["/bin/bash", "-c"]

# The base image points apt at snapshots.ros.org, which now answers 403; packages.ros.org
# still serves Noetic for focal (current ros.key).
ADD https://raw.githubusercontent.com/ros/rosdistro/master/ros.key /tmp/ros.key
RUN gpg --dearmor -o /usr/share/keyrings/ros-archive-keyring.gpg /tmp/ros.key \
    && rm /tmp/ros.key \
    && echo "deb [signed-by=/usr/share/keyrings/ros-archive-keyring.gpg] http://packages.ros.org/ros/ubuntu focal main" \
        > /etc/apt/sources.list.d/ros1-latest.list \
    && rm -f /etc/apt/sources.list.d/ros1-snapshots.list

RUN apt-get update && apt-get install -y --no-install-recommends \
        python3-catkin-tools python3-vcstool python3-numpy git ca-certificates \
        autoconf automake libtool libgoogle-glog-dev libgflags-dev \
        libfmt-dev libyaml-cpp-dev libopencv-dev \
        ros-noetic-cv-bridge ros-noetic-image-geometry ros-noetic-image-transport \
        ros-noetic-pcl-ros ros-noetic-tf-conversions ros-noetic-tf2-ros \
        ros-noetic-dynamic-reconfigure ros-noetic-rosbag ros-noetic-rostopic \
        ros-noetic-eigen-conversions ros-noetic-cmake-modules \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /catkin_ws
COPY dependencies.yaml /tmp/dependencies.yaml
RUN mkdir -p src && cd src && vcs import < /tmp/dependencies.yaml \
    && for d in */; do (cd "$d" && echo "$d $(git rev-parse --short HEAD)"); done | tee /catkin_ws/dep_commits.txt
COPY . /catkin_ws/src/ESVIO_AA

ENV MAKEFLAGS=-j3
RUN source /opt/ros/noetic/setup.bash \
    && catkin init && catkin config --extend /opt/ros/noetic \
        --cmake-args -DCMAKE_BUILD_TYPE=Release && catkin config --merge-devel \
    && catkin build --no-status -j3 -p 3 esvo_core esvio_image_representation

COPY docker /esvio_docker
RUN chmod +x /esvio_docker/*.sh && useradd -m -s /bin/bash esvio && mkdir -p /out && chown esvio /out
USER esvio
ENTRYPOINT ["/esvio_docker/entrypoint.sh"]
CMD ["/esvio_docker/run_demo.sh"]
