# example_pubsub

Small example showing a publisher (broadcaster) and a subscriber (receiver) using rclpy.

Usage (after building the workspace and sourcing):

Run the broadcaster:

  ros2 run example_pubsub broadcaster

Run the receiver:

  ros2 run example_pubsub receiver

The broadcaster publishes a std_msgs/String message on topic `chatter` once per second.
