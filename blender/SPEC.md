# Chuẩn mẫu 3D cho game Xanh Thẳm

Game lặn biển ngắm cảnh chạy trên trình duyệt (Three.js, shader tự viết). Đẹp là yêu cầu số một.
Look mục tiêu: phim tài liệu biển pha game ABZÛ. Hình khối đúng giải phẫu, dáng mềm, màu rực.

## Đồ nghề
- Blender 5.3.1: `/Applications/Blender.app/Contents/MacOS/Blender --background --factory-startup --python blender/<file>.py`
- `blender/lib.py` lo sẵn: `mesh_obj`, `loft`, `tube`, `merge`, `modifier`, `lod`, `bake_ao`, `export`, `preview`, `srgb`, `fbm`. Đọc nó trước. Đừng sửa lib.py (người khác đang dùng chung); cần thêm hàm thì viết trong file của mình.
- `node tools/glbinfo.mjs tho/models/<file>.glb` in ra lưới, số tam giác, khung bao, khoảng giá trị.
- Không tải gì từ mạng về. Được xem ảnh tham khảo trên web, nhưng hình phải tự dựng.

## Hệ toạ độ và dữ liệu (bắt buộc)
- Hệ game: +Y lên, +Z là hướng mũi con vật, đơn vị mét. `lib.py` tự đổi sang Blender. Không để lại transform trên object (glbinfo sẽ báo `CÓ TRANSFORM`).
- `COLOR_0`: rgb = màu bề mặt tuyến tính (albedo thật, KHÔNG vẽ sẵn bóng đổ hay ánh sáng), a = AO do `bake_ao`.
- `_MAT` (vec4): x = độ nhám 0..1, y = độ xuyên sáng 0..1 (vây mỏng, mép san hô: cao; thân: 0), z và w = mặt nạ chuyển động, ghi rõ ở phần việc của từng mẫu.
- Không texture, không material, không animation: chuyển động do shader của game làm.
- Pháp tuyến phải quay ra ngoài (kiểm tra: đặt cạnh nguồn sáng trong preview không bị đen). Tấm mỏng (vây) làm hai mặt thật hoặc có bề dày nhỏ, vì game tắt vẽ mặt sau.
- Bám sát ngân sách tam giác. Đỉnh dồn vào chỗ mắt nhìn: đầu, mắt, mép vây, chỗ đổi màu. Dải màu phải sắc: đặt vòng đỉnh đúng chỗ đổi màu.

## Cách làm việc
- Dựng, chụp `preview` nhiều góc, MỞ ẢNH RA XEM bằng tool Read, so với ảnh thật của con đó, sửa cái sai nhất trước. Lặp tới khi người lạ nhìn vào gọi đúng tên con vật và thấy đẹp. Ít nhất 3 vòng.
- Ảnh thử để ở `/private/tmp/claude-501/s/746520621220/scratchpad/`, không để trong dự án.
- Chỉ ghi vào file được giao. Không mở máy chủ, không đụng `src/`, không cài gói.
- Một phiên khác đang đo hình trên cùng máy: mỗi lúc chỉ chạy MỘT Blender, ảnh thử tối đa 1400x900.

# ĐỢT 2 (24/12, sáng)

Người chơi đã khen cảnh hiện tại đẹp và muốn: thêm cá, thêm san hô, thú lớn nhìn gần phải nét, và một thế giới TRÊN MẶT NƯỚC (thuyền, đảo, chim) để ngoi lên ngắm trời ban ngày, hoàng hôn, ban đêm.
Mọi luật ở trên vẫn áp dụng (hệ toạ độ, `COLOR_0`, `_MAT`, preview nhiều vòng, một Blender mỗi lúc). Khác biệt duy nhất được ghi rõ dưới đây.
Có tới bốn người dựng cùng lúc, nên: chỉ ghi vào đúng file được giao, chép bản sao file cũ vào scratchpad trước khi sửa, và KHÔNG làm hỏng tên lưới đang có (game đang chạy đọc các tên đó).

## Texture (chỉ cho cá voi và rùa)
- Được dùng UV + ảnh, vì màu theo đỉnh không đủ nét khi nhìn gần. Xuất kèm `TEXCOORD_0` (hàm xuất riêng trong file của mình, giống `lib.export` nhưng `export_texcoords=True`).
- `tho/models/<con>_c.jpg`: màu bề mặt (sRGB, không vẽ sẵn bóng). `tho/models/<con>_n.jpg`: r,g = pháp tuyến tangent-space (chuẩn OpenGL, +Y), b = độ nhám. Game nạp ảnh với `flipY = false`, tức là đúng quy ước UV của glTF.
- `COLOR_0.a` vẫn là AO, `COLOR_0.rgb` vẫn để màu gần đúng (dùng khi ảnh chưa tải xong), `_MAT` giữ nguyên nghĩa cũ.
- Rùa: 1024x1024. Cá voi: 2048x2048. JPG chất lượng ~88, mỗi ảnh dưới 900 KB.

## Cá mới (thêm vào fish.glb, `<tên>_lod0` 1.800-2.400 tam giác, `<tên>_lod1` 130-180; dài = 1, z từ -0,5 tới 0,5, y như cá cũ)
snapper (cá hồng sọc xanh, Lutjanus kasmira) · chromis (cá thia xanh lơ, Chromis viridis) · sergeant (cá thia năm sọc, Abudefduf vaigiensis) · barracuda (cá nhồng vằn, Sphyraena qenie) · batfish (cá tai tượng biển, Platax teira) · lionfish (cá mao tiên, Pterois volitans) · napoleon (cá bàng chài gù, Cheilinus undulatus) · angel (cá chim hoàng đế trưởng thành, Pomacanthus imperator) · trigger (cá bò bông, Balistoides conspicillum) · boxfish (cá nóc hòm vàng, Ostracion cubicus còn nhỏ)

## San hô: LOD xa và loài mới (corals.glb)
- MỌI biến thể đang có và mới đều thêm `<tên>_<biến thể>_lod2`: tối đa 90 tam giác, dùng khi cây cao chưa tới ~25 điểm ảnh. Giữ đúng bóng dáng và màu trung bình; cành mảnh thì gộp thành vài khối/tấm thô. Không được có lỗ thủng nhìn xuyên.
- Loài mới (lod0/lod1/lod2, ngân sách như loài cũ cùng cỡ): cabbage ×2 (san hô bắp cải Turbinaria, phiến cuộn vàng xanh, to) · pillar ×2 (san hô cột Porites cylindrica/Goniopora) · gorgon ×2 (san hô roi bụi, cây nến) · cup ×2 (san hô mặt trời Tubastraea, chùm đài cam, mọc chỗ khuất) · mushroom ×1 (san hô nấm Fungia nằm trên cát) · xmas ×2 (giun cây thông Spirobranchus, cặp xoắn nhỏ cao ~6 cm, rất ít tam giác) · vase ×2 (hải miên tai voi/bình hoa) · sargas ×2 (rong mơ cao 1,2 m khi cỡ 1, có phao khí tròn, `_MAT.z` = độ đung đưa tăng dần tới ngọn)

## Thú mới (mỗi con một GLB riêng, khai trong animals.json như thú cũ)
- dolphin (cá heo quay Stenella longirostris, dài 2,0 m, ~9k tam giác): `_MAT` như cá voi (z = vây ngực có dấu, w = vây đuôi), thân uốn lên xuống.
- ray (cá đuối chấm xanh Taeniura lymma, dài cả đuôi 0,75 m, ~5k): `_MAT.z` = khoảng cách ra mép đĩa 0..1, có dấu theo bên trái/phải.
- moray (cá lịch khổng lồ Gymnothorax javanicus, phần thò ra khỏi hốc dài 0,9 m, gốc ở z = 0, đầu ở +Z, ~5k): `_MAT.z` = 0 ở gốc tới 1 ở đầu, `_MAT.w` = 1 ở hàm dưới (để game há miệng).

## Trên mặt nước (surface.glb, isles.glb; `y = 0` là mặt nước)
- `boat`: thuyền gỗ chở khách lặn kiểu Nha Trang, dài ~12 m, mũi về +Z: vỏ xanh dương, viền đỏ và vàng, hai con mắt vẽ ở mũi, cabin gỗ có mái, lan can, giàn treo bình khí, thang lặn thòng xuống nước ở đuôi, bánh lái, chân vịt. Đáy thuyền dựng kỹ vì người lặn nhìn từ dưới lên. ~24k tam giác, `boat_lod1` ~3k. `_MAT.w` = 1 ở mặt bóng đèn/cửa sổ sáng ban đêm.
- `thung`: thúng chai tre đan tròn, đường kính 2 m, có mái chèo. ~3k.
- `buoy`: phao tròn cam-trắng có cờ lặn (đỏ, sọc trắng chéo). ~900.
- `tern`: chim nhàn biển sải cánh 1 m, `_MAT.z` = khoảng cách ra đầu cánh có dấu (game tự vỗ cánh). ~500 tam giác.
- `tho/models/surface.json`: `{ "lamps": [[x,y,z],...], "bow": [x,y,z] chỗ buộc neo, "ladder": [x,y,z] }`.
- `isle_0`..`isle_5` (isles.glb): đảo đá vôi như Hạ Long/Lan Hạ. Vách đứng xám trắng có sọc nước chảy đen và vàng nâu, ngấn lõm sát mặt nước, cây rậm phủ đỉnh và bám gờ đá. Sáu dáng khác hẳn nhau, cao 25-110 m, rộng 50-240 m: tháp nhọn cao, dãy nhiều đỉnh, phiến nghiêng, cặp đá đôi, vòm thủng, đảo thấp có bãi cát trắng và hàng dừa. Mỗi đảo 12-18k tam giác. Nhìn từ mặt nước, cách 150-600 m, nên hình dáng nổi trên nền trời là quan trọng nhất. `_MAT.y` = 1 ở cây, 0 ở đá, `_MAT.z` = 1 ở dải đá ướt sát nước. Bỏ phần chìm dưới y = -3.
