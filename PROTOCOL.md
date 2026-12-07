# Uplink protocol, version 1

What one robot sends the server. `inlierpp.uplink` writes it, and CoMMergepp reads it with its own code.
The two repos share this spec and a fixture, not Python types.

A robot's uplink is a **stream** of payloads (`bytes`): one header, then one message per new keyframe in the order the robot made them.
The transport (zmq, ROS `uint8[]`, a file) carries each payload whole and adds the robot's id. The bytes-sent metric is `len(payload)`.

## Conventions

- Integers marked `uleb` are unsigned LEB128: 7 bits a byte, low bits first, high bit set on every byte but the last.
- `f4` is little-endian IEEE float32, `f8` is float64, and `u2` / `u4` are little-endian unsigned integers.
- `deflate` is a raw deflate stream (RFC 1951, no zlib header or checksum), written by zlib at level 9 with `wbits = -15`. It ends itself: a reader finds the next field after its final block (`zlib.decompressobj(-15)`, `unused_data`).

## Header: the stream's first payload, 6 bytes

| bytes | field | |
|---|---|---|
| 1 | `version` | `1` |
| 1 | `mode` | bits 0-3: `uplink.residual_bits` (0-8); bit 4: `uplink.incremental` |
| 4 | `layout` | `u4`, CRC-32 of the token layout (below) |

`layout` is `zlib.crc32` of `N_h N_r N_s N_a` as `u2` each, followed by `z_min z_max r_max xy_max` as `f8` each, all from the robot's resolved InLiER config.
The server rejects a stream whose `version` it does not read, or whose `layout` differs from its own InLiER config.
Residuals decode through the bin layout, so a mismatch would rebuild wrong keypoints without any error.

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

**Incremental** (`mode` bit 4). Each GeLiFiSH track goes on the link once, with the first keyframe that holds it.
Tracks are numbered in the order sent, starting at 0: this message's new tracks are `base, base+1, …`, in `tokens` order.
`flips` lists the earlier-sent tracks that joined or left the keyframe since the robot's previous keyframe. The keyframe's tracks are the previous ones, XOR the flips, plus the new ones.
Each message depends on the ones before it, so delivery must keep the order. A lost message leaves a gap in the numbering (`base` tells), and its flips are lost with it.

**Full** (not incremental). Each message carries every token of its keyframe, and has no `base` or `flips`.

## Size

A message is exactly the layout stage1 counted (`Message.nbytes`, plus `loop_nbytes` per closure), except for an empty `tokens` or `flips`.
stage1 counted 0 bytes there and this layout sends 2, so the reader can tell where each field ends.
On HeLiPR Town1-3 that adds 50 bytes over 8085 messages (2.16 MB).
