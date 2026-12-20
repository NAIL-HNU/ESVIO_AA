#!/bin/bash
# Source the ROS workspace, then run the given command.
source /catkin_ws/devel/setup.bash
exec "$@"
