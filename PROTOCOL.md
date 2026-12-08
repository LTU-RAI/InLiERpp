# Uplink protocol, version 1

What one robot sends the server. `inlierpp.uplink` writes it, and CoMMergepp reads it with its own code.
The two repos share this spec and a fixture, not Python types.

A robot's uplink, for one run, is a **stream key** followed by a **stream** of keyframe messages (`bytes`), one per new keyframe in the order the robot made them.
The transport (Tok2Me: zmq, a ROS topic, a file) carries each payload whole, in an envelope of its own that names the robot.
The bytes-sent metric is the sum of `len(payload)` over keyframe messages. The key and the envelope are transport overhead, as in stage1, and are reported apart if at all.

## Conventions

- Integers marked `uleb` are unsigned LEB128: 7 bits a byte, low bits first, high bit set on every byte but the last.
- `f4` is little-endian IEEE float32, `f8` is float64, and `u2` / `u4` are little-endian unsigned integers.
- `deflate` is a raw deflate stream (RFC 1951, no zlib header or checksum), written by zlib at level 9 with `wbits = -15`. It ends itself: a reader finds the next field after its final block (`zlib.decompressobj(-15)`, `unused_data`).

## Stream key

Before a robot's first keyframe message, the transport sends its **stream key**: one `u4`, the CRC-32 (`zlib.crc32`) of what a reader must share with the robot to decode its stream.
`Uplink.key` (`inlierpp.uplink.stream_key`) computes it as the CRC-32 of these fields, packed in order:

| field | encoding |
|---|---|
| protocol version (`1`) | `u1` |
| `uplink.residual_bits` (0-8) | `u1` |
| `uplink.incremental` | `u1` (0 or 1) |
| `N_h N_r N_s N_a` | `u2` each |
| `z_min z_max r_max xy_max` | `f8` each |

The token-layout fields come from the resolved InLiER config.
The server computes the same key from its own config and refuses a stream whose key differs.
Residuals decode through the bin layout, so a disagreement would otherwise rebuild wrong keypoints without any error.
The key is not part of any message or of the bytes-sent metric. How it travels, and anything else the session needs (robot id, restarts), is the transport's (Tok2Me).
On ROS 2, `inlierpp_ros` sends the key as the first message of the robot's uplink topic: a 4-byte payload, which no keyframe message can be (the shortest is 39 bytes).

## Keyframe message

| bytes | field | present |
|---|---|---|
| `uleb` | `k`: keyframe id (scan index) | always |
| 24 | `pose`: sensor → robot world, rotation vector then translation, 6 `f4` | always |
| 12 | `plane`: ground plane of the keyframe's scan, `(gz, gx, gy)` with `z = gz + gx·x + gy·y` in the sensor frame, 3 `f4` | always |
| `uleb` | `base`: link index of this message's first new track | incremental |
| `deflate` | `tokens`: token ids, sorted ascending, as `uleb` gaps (first gap from 0) | always |
| `⌈3·n·bits/8⌉` | `res`: residual codes, `n` = number of tokens, 3 codes per token (range, azimuth, height), `bits` each, MSB first, packed, zero-padded to a byte | always (0 bytes when `n` or `bits` is 0) |
| `deflate` | `flips`: link indices, as `tokens` | incremental |
| `uleb` + 24 | `loops`: zero or more of the robot's own closures from this keyframe, each a match keyframe id then `T` (`p_match = T · p_k`, as `pose`) | to the end |

An empty `tokens` or `flips` is an empty `deflate` stream, 2 bytes (`03 00`): every field is always there, so a reader finds each one from the mode alone.

Token ids pack `(height, range, shape, azimuth)` bins the way InLiER does (`inlier.pack_token_ids`).

**Ground frame.** The receiver rebuilds `T_ground`, sensor → ground-aligned, as `inlier.align_ground((-gx, -gy, 1), (0, 0, gz))`.

**Residuals.** In the ground-aligned frame, a keypoint's offset from its token's bin centre is cut into `2^bits` equal steps per axis, and the code is the step it falls in.
A keypoint is rebuilt at the step's centre.
Range bins are `min(r_max, xy_max) / N_r` wide and centred at `(rb + ½)·width`.
Azimuth bins are `2π / N_a` wide and centred at `ab·width − π`.
Height bins split `[z_min, z_max]` into `N_h`.
The robot computes residuals against `T_ground` at float64. The receiver's float32 plane puts its rebuilt frame within about 1e-7 m of that.

**Incremental** (`uplink.incremental`, fixed by the stream key). Each GeLiFiSH track goes on the link once, with the first keyframe that holds it.
Tracks are numbered in the order sent, starting at 0: this message's new tracks are `base, base+1, …`, in `tokens` order.
`flips` lists the earlier-sent tracks that joined or left the keyframe since the robot's previous keyframe. The keyframe's tracks are the previous ones, XOR the flips, plus the new ones.
Each message depends on the ones before it, so delivery must keep the order. A lost message leaves a gap in the numbering (`base` tells), and its flips are lost with it.

**Full** (not incremental). Each message carries every token of its keyframe, and has no `base` or `flips`.

## Size

A message is exactly the layout stage1 counted (`Message.nbytes`, plus `loop_nbytes` per closure), except for an empty `tokens` or `flips`.
stage1 counted 0 bytes there and this layout sends 2, so the reader can tell where each field ends.
On HeLiPR Town1-3 that adds 50 bytes over 8085 messages (2.16 MB).

## Fixture

`fixtures/uplink_v1.npz` holds one robot's stream (its key included): HeLiPR Town1 Aeva, scans 14800-15260, 72 keyframes, 7 closures, incremental at 4 bits.
The npz holds the payloads, what the encoder took to write them, and what a reader must decode from them: pose, `T_ground`, `base`, token ids, keypoints rebuilt in the sensor frame, each keyframe's members, and closures.
`fixtures/make_uplink_v1.py` documents the arrays and regenerates them.
InLiERpp's `tests/test_uplink.py` re-encodes the inputs and checks the payloads byte for byte.
A reader (CoMMergepp) copies the fixture and checks its decoded output against the `dec_*` arrays.
