# Uplink protocol, version 1

What one robot sends the server. `inlierpp.uplink` writes it, and CoMMergepp reads it with its own code.
The two repos share this spec and a fixture, not Python types.

A robot's uplink, for one run, is a **hello** followed by a **stream** of keyframe messages (`bytes`), one per new keyframe in the order the robot made them.
The transport (Tok2Me: zmq, a ROS topic, a file) carries each payload whole, in an envelope of its own that names the robot, the session and the kind (hello or keyframe).
The bytes-sent metric is the sum of `len(payload)` over keyframe messages. The hello and the envelope are transport overhead, as in stage1, and are reported apart if at all.

## Conventions

- Integers marked `uleb` are unsigned LEB128: 7 bits a byte, low bits first, high bit set on every byte but the last.
- `f4` is little-endian IEEE float32, `f8` is float64, and `u2` / `u4` are little-endian unsigned integers.
- `deflate` is a raw deflate stream (RFC 1951, no zlib header or checksum), written by zlib at level 9 with `wbits = -15`. It ends itself: a reader finds the next field after its final block (`zlib.decompressobj(-15)`, `unused_data`).

## Hello

A JSON object, sent before the first keyframe message and again whenever the transport reconnects (on ROS: a `transient_local` topic, so a late or restarted server still gets it).
`Uplink.hello()` gives InLiERpp's fields, and the transport adds its own (robot, sensor, sequence or site, odometry, start time).

| field | | the server |
|---|---|---|
| `protocol` | `1`, this spec's version | refuses a version it does not read |
| `residual_bits` | `uplink.residual_bits`, 0-8 | refuses a value other than its own |
| `incremental` | `uplink.incremental` | refuses a value other than its own |
| `layout` | CRC-32 of the token layout (below) | refuses a value other than its own InLiER config's |
| `session` | random 32-bit id, new each run of the robot | on a new one, drops that robot's link state (track table, members): its keyframe ids and link indices restart |
| `versions` | `inlierpp`, `gelifish`, `inlier`, `optkey` package versions | logs |
| `config` | the robot's `inlierpp` and `uplink` sections, sensor overrides merged in | logs |

`layout` is `zlib.crc32` of `N_h N_r N_s N_a` as `u2` each, followed by `z_min z_max r_max xy_max` as `f8` each, all from the robot's resolved InLiER config.
Residuals decode through the bin layout, so a mismatch would rebuild wrong keypoints without any error.
The decoder needs only `residual_bits`, `incremental` and the layout, all of which the server's own config holds: the hello checks that the robot agrees, ties a stream to one run of the robot, and records what produced it.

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

## Fixture

`fixtures/uplink_v1.npz` and `fixtures/uplink_v1_hello.json` hold one robot's stream: HeLiPR Town1 Aeva, scans 14800-15260, 72 keyframes, 7 closures, incremental at 4 bits.
The npz holds the payloads, what the encoder took to write them, and what a reader must decode from them: pose, `T_ground`, `base`, token ids, keypoints rebuilt in the sensor frame, each keyframe's members, and closures.
`fixtures/make_uplink_v1.py` documents the arrays and regenerates them.
InLiERpp's `tests/test_uplink.py` re-encodes the inputs and checks the payloads byte for byte.
A reader (CoMMergepp) copies the fixture and checks its decoded output against the `dec_*` arrays.
