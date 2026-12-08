# A robot's uplink stream (InLiERpp's PROTOCOL.md) on <robot>/inlierpp/uplink, one message per element, in order:
# first the stream key, 4 bytes (u4, little-endian: inlierpp.Uplink.key), then one keyframe message per new
# keyframe.  A keyframe message is never shorter than 39 bytes, so a 4-byte message is always a key: a robot
# that restarts begins a new stream with a new key.  Under uplink.incremental each keyframe message depends on
# the earlier ones, so the topic is reliable and keeps them all.  The bytes-sent metric counts keyframe
# messages only, their length alone.
uint8[] payload
