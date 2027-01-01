// Every word a player reads, in both languages side by side: key: [English, Vietnamese]. This is the only file with Vietnamese in it; `npm test` checks that nothing is missing.
// A key ending in _ says more about the key before it: what a control does, or the line under a name in the dive log.
export const TEXT = {
  name: ['Xanh Thẳm', 'Xanh Thẳm'], lang: ['Language', 'Ngôn ngữ'],
  // opening the game
  loading: ['Dropping anchor', 'Đang thả neo'], no_webgl: ['This browser could not open WebGL2. Try a recent Chrome or Safari.', 'Trình duyệt này không mở được WebGL2. Thử Chrome hoặc Safari bản mới.'], no_sea: ['The sea could not be loaded. Try reloading the page.', 'Không nạp được biển. Tải lại trang thử xem.'],
  // the title and the pause screen
  intro: ['Vietnamese for “deep blue”. There is nothing to win. Just swim: the deeper you go, the stranger it gets. Go slowly and the fish come closer.', 'Không có gì phải thắng. Cứ bơi, càng xuống sâu cảnh càng lạ. Bơi chậm thì cá lại gần.'],
  back: ['The sea is still here. Your dive log has {n} of {all} pages.', 'Biển vẫn ở đó. Sổ lặn của bạn có {n} trên {all} trang.'], dive: ['Dive in', 'Lặn xuống'],
  paused: ['Paused', 'Nghỉ chút'], waiting: ['The sea will wait for you.', 'Biển đứng yên chờ bạn.'], resume: ['Keep swimming', 'Bơi tiếp'],
  time: ['Time of day', 'Giờ lặn'], noon: ['Noon', 'Trưa'], sunset: ['Sunset', 'Hoàng hôn'], night: ['Night', 'Đêm'], view: ['View', 'Góc nhìn'], behind: ['From behind', 'Nhìn từ sau lưng'], eyes: ['Diver’s eyes', 'Mắt thợ lặn'],
  device: ['What you play with', 'Bạn chơi bằng gì'], mouse: ['Mouse', 'Chuột'], track: ['Trackpad', 'Trackpad'], kb: ['Keyboard only', 'Chỉ bàn phím'], pad: ['Gamepad', 'Tay cầm'],
  // buttons while swimming
  log: ['Dive log', 'Sổ lặn'], auto: ['Auto tour', 'Tự ngắm'], mute: ['Mute', 'Tắt tiếng'], unmute: ['Unmute', 'Bật tiếng'], pause: ['Pause', 'Nghỉ'], light: ['Light', 'Đèn'], photo: ['Photo', 'Chụp'], fast: ['Fast', 'Nhanh'], new_photo: ['The photo you just took', 'Ảnh vừa chụp'],
  // how to play
  click: ['Click once', 'Bấm một cái'], click_: ['follow the pointer, click again to stop', 'tự bơi theo con trỏ, bấm nữa thì dừng'], hold_left: ['Hold left button', 'Giữ chuột trái'], hold_left_: ['swim to the pointer, let go to drift', 'bơi về phía con trỏ, buông là trôi'], hold_right: ['Hold right button', 'Giữ chuột phải'], hold_right_: ['look around', 'nhìn quanh'], wheel: ['Scroll', 'Lăn chuột'], wheel_: ['closer, further', 'lại gần, ra xa'],
  swipe: ['Two-finger swipe', 'Vuốt hai ngón'], swipe_: ['look around', 'nhìn quanh'], pinch: ['Pinch', 'Chụm hai ngón'], pinch_: ['closer, further', 'lại gần, ra xa'], hold_w: ['Hold W', 'Giữ W'], hold_w_: ['swim where you look', 'bơi về phía đang nhìn'],
  wasd: ['W A S D', 'W A S D'], wasd_: ['forward, left, stop, right', 'bơi tới, rẽ trái, dừng, rẽ phải'], arrows: ['Arrow keys', 'Phím mũi tên'], arrows_: ['look around, hold W to swim there', 'nhìn quanh, giữ W thì bơi về phía đó'], space_c: ['Space, C', 'Space, C'], space_c_: ['up, down', 'bơi lên, lặn xuống'], hold_e: ['Hold E', 'Giữ E'], hold_e_: ['swim fast', 'bơi nhanh'],
  left_stick: ['Left stick', 'Cần trái'], left_stick_: ['swim, turn', 'bơi, rẽ'], right_stick: ['Right stick', 'Cần phải'], right_stick_: ['look around', 'nhìn quanh'], rt: ['RT', 'RT'], rt_: ['full speed, left stick for up and down', 'bơi hết sức, cần trái để lên xuống'], a_b: ['A, B', 'A, B'], a_b_: ['up, down', 'lên, xuống'], x_y: ['X, Y', 'X, Y'], x_y_: ['light, photo', 'đèn pin, chụp ảnh'], rb_lb: ['RB, LB', 'RB, LB'], rb_lb_: ['view, auto tour', 'góc nhìn, tự ngắm'],
  drag: ['Hold and drag', 'Giữ và kéo'], drag_: ['swim, turn, up and down', 'bơi, rẽ, lên xuống'], finger: ['Second finger', 'Ngón thứ hai'], finger_: ['look around', 'nhìn quanh'], let_go: ['Let go', 'Buông tay'], let_go_: ['drift, then the camera films by itself', 'trôi, rồi máy tự quay phim'],
  f: ['F', 'F'], f_: ['light', 'đèn pin'], v: ['V', 'V'], v_: ['view', 'góc nhìn'], t: ['T', 'T'], t_: ['time of day', 'đổi giờ'], p: ['P', 'P'], p_: ['photo', 'chụp ảnh'], l: ['L', 'L'], l_: ['dive log', 'sổ lặn'], h: ['H', 'H'], h_: ['auto tour', 'tự ngắm'],
  // hints that float by while swimming
  go_mouse: ['Click once to follow the pointer, click again to stop', 'Bấm một cái để bơi theo con trỏ, bấm nữa thì dừng'], go_track: ['Click once to follow the pointer, swipe with two fingers to look around', 'Bấm một cái để bơi theo con trỏ, vuốt hai ngón để nhìn quanh'], go_kb: ['Hold W to swim, arrow keys to look around', 'Giữ W để bơi, phím mũi tên để nhìn quanh'], go_pad: ['Left stick to swim, right stick to look around', 'Cần trái để bơi, cần phải để nhìn quanh'], go_touch: ['Hold and drag to swim, second finger to look around', 'Giữ và kéo để bơi, ngón thứ hai để nhìn quanh'],
  new_track: ['Swipe with two fingers to look around. Click once to follow the pointer, click again to stop', 'Vuốt hai ngón để nhìn quanh. Bấm một cái để bơi theo con trỏ, bấm nữa thì dừng'], new_kb: ['Arrow keys to look around, hold W to swim that way', 'Phím mũi tên để nhìn quanh, giữ W thì bơi về phía đó'], following: ['Following the pointer. Click again to stop', 'Đang tự bơi theo con trỏ. Bấm nữa thì dừng'],
  slowly: ['Slow down and the fish come closer', 'Bơi chậm lại, cá sẽ tới gần'], try_light: ['Press F for your light: down deep it gives the coral its red back', 'Bấm F bật đèn: dưới sâu, đèn trả lại màu đỏ cho san hô'], try_eyes: ['Press V to see through the diver’s eyes', 'Bấm V để nhìn qua mắt thợ lặn'], try_up: ['Swim all the way up to put your head above the water. Press T for noon, sunset, night', 'Bơi lên tới nơi thì nhô đầu khỏi mặt nước. Bấm T để đổi trưa, hoàng hôn, đêm'], try_watch: ['Or press H and just watch', 'Bấm H rồi ngồi xem cũng được'],
  touch_up: ['Swim all the way up to put your head above the water', 'Bơi lên tới nơi thì nhô đầu khỏi mặt nước được'], touch_pause: ['Tap Pause to change the time of day and the view', 'Bấm Nghỉ để đổi giờ và góc nhìn'], touring: ['Auto tour. Press any key to steer again', 'Tự ngắm. Chạm phím nào cũng cầm lái lại'], touch_touring: ['Auto tour. Hold the screen to steer again', 'Tự ngắm. Giữ tay lên màn hình là cầm lái lại'], current: ['The current is strong out there, it is carrying you back', 'Ngoài kia nước chảy xiết, dòng đưa bạn về'],
  // the dive log around its pages
  met: ['Met', 'Đã gặp'], not_met: ['Not met yet', 'Chưa gặp'], not_met_: ['Swim slowly and stay beside it.', 'Bơi chậm, ở cạnh nó một lúc.'], been: ['Visited', 'Đã tới'], not_been: ['Not visited yet', 'Chưa tới'], not_been_: ['One more place to find.', 'Còn một chỗ bạn chưa tới.'], places: ['Places', 'Những chỗ để tới'],
  photos: ['Your photos', 'Ảnh bạn chụp'], no_photos: ['None yet. Press P or the Photo button.', 'Chưa có tấm nào. Bấm P hoặc nút Chụp.'], caption: ['{what}, {depth} m', '{what}, {depth} mét'], download: ['Download', 'Tải về'], saved: ['Saved', 'Đã lưu'], not_saved: ['Could not save it', 'Chưa lưu được'],
  // the pages of the dive log: animals
  clown: ['Clownfish', 'Cá hề'], clown_: ['Lives among sea anemones. The slime on its skin keeps them from stinging it.', 'Sống chung với hải quỳ. Lớp nhớt trên da giữ cho nó không bị chích.'],
  anthias: ['Anthias', 'Cá anthias'], anthias_: ['Almost the whole school is female. When the male is gone, one of them turns into a male.', 'Cả đàn gần như toàn cá cái. Con đực mất đi thì một con cái đổi thành đực.'],
  fusilier: ['Fusilier', 'Cá miền'], fusilier_: ['By day it streams past, feeding on plankton. By night it sleeps in gaps in the coral.', 'Ngày bơi thành dòng ăn phù du, đêm về ngủ trong kẽ san hô.'],
  butterfly: ['Butterflyfish', 'Cá bướm'], butterfly_: ['Many kinds stay in pairs for years.', 'Nhiều loài sống thành đôi suốt nhiều năm.'],
  bluetang: ['Blue tang', 'Cá đuôi gai xanh'], bluetang_: ['Each side of its tail hides a spine as sharp as a scalpel.', 'Hai bên gốc đuôi giấu cái gai sắc như dao mổ.'],
  banner: ['Bannerfish', 'Cá bướm cờ'], banner_: ['Its back fin trails off into a long white pennant.', 'Vây lưng kéo dài thành dải trắng như lá cờ đuôi nheo.'],
  idol: ['Moorish idol', 'Cá thù lù'], idol_: ['A mouth like a straw, for pulling food out of cracks in the rock.', 'Miệng dài như cái ống, để rút mồi trong khe đá.'],
  parrot: ['Parrotfish', 'Cá mó'], parrot_: ['Bites off coral and lets it out as white sand. Some make hundreds of kilos a year.', 'Gặm san hô rồi thải ra cát trắng, có con làm ra hàng trăm ký cát mỗi năm.'],
  turtle: ['Sea turtle', 'Rùa biển'], turtle_: ['Asleep, it can hold its breath for hours.', 'Lúc ngủ nó nín thở được vài tiếng.'],
  manta: ['Manta ray', 'Cá đuối manta'], manta_: ['The largest brain of any fish.', 'Bộ não lớn nhất trong các loài cá.'],
  shark: ['Blacktip reef shark', 'Cá mập vây đen'], shark_: ['Shy of people. It usually glides by for a look and leaves.', 'Nhát người. Thường chỉ lượn qua nhìn rồi đi.'],
  jack: ['Trevally', 'Cá khế'], jack_: ['Hundreds of them wheel round in a column. Swim into the middle.', 'Hàng trăm con xoay thành cột. Bơi vào giữa mà xem.'],
  sardine: ['Sardines', 'Cá mòi'], sardine_: ['They pack into a ball so that a hunter can hardly pick out one.', 'Dồn thành khối để kẻ săn mồi khó chọn được một con.'],
  whale: ['Humpback whale', 'Cá voi lưng gù'], whale_: ['The male’s song lasts up to twenty minutes and carries for many kilometers.', 'Con đực hát bài dài tới hai mươi phút, vang xa nhiều cây số.'],
  jelly: ['Glowing jellyfish', 'Sứa phát sáng'], jelly_: ['No heart, no brain, no bones. Its kind was here before the dinosaurs.', 'Không tim, không não, không xương. Có mặt trước cả khủng long.'],
  snapper: ['Bluestripe snapper', 'Cá hồng bốn sọc'], snapper_: ['By day they crowd together, almost still. By night they scatter to feed.', 'Ngày tụ thành đám gần như đứng yên, đêm tản ra kiếm ăn.'],
  chromis: ['Blue-green chromis', 'Cá thia xanh'], chromis_: ['One scare and the whole school is gone into the coral.', 'Có động là cả đàn chui tọt vào bụi san hô.'],
  sergeant: ['Sergeant major', 'Cá thia sọc'], sergeant_: ['The male guards the eggs, and his skin turns a deep blue while he does.', 'Con đực canh trứng, lúc đó da nó ngả sang màu xanh đậm.'],
  batfish: ['Batfish', 'Cá tai tượng biển'], batfish_: ['Gentle and curious, it likes to follow divers.', 'Hiền và tò mò, hay bơi theo thợ lặn.'],
  angel: ['Emperor angelfish', 'Cá chim hoàng đế'], angel_: ['When young it looks like another fish: rings of white and blue.', 'Lúc nhỏ nó mang hoa văn khác hẳn: những vòng trắng xanh.'],
  trigger: ['Clown triggerfish', 'Cá bò bông bi'], trigger_: ['The spine on its back locks upright. Once it is wedged in a crack, nobody can pull it out.', 'Lưng có cái gai khoá được. Chui vào khe rồi dựng gai lên thì không ai lôi ra nổi.'],
  boxfish: ['Boxfish', 'Cá nóc hòm'], boxfish_: ['Its body is a hard box of bone, so it swims with its fins alone.', 'Người là cái hộp xương cứng, nên bơi toàn bằng vây.'],
  lionfish: ['Lionfish', 'Cá mao tiên'], lionfish_: ['Beautiful, but do not touch. The spines on its back are venomous.', 'Đẹp nhưng đừng chạm. Tia vây lưng có nọc.'],
  napoleon: ['Napoleon wrasse', 'Cá bàng chài gù'], napoleon_: ['Up to two meters long. Some females that live long enough turn into males.', 'Dài tới hai mét. Một số con cái sống lâu thì đổi thành con đực.'],
  barracuda: ['Barracuda', 'Cá nhồng'], barracuda_: ['Hangs as still as a log, then reaches its prey in one dash.', 'Đứng im như khúc gỗ, rồi phóng một cú là tới con mồi.'],
  ray: ['Blue-spotted ray', 'Cá đuối chấm xanh'], ray_: ['The spine on its tail is venomous, but it only uses it when stepped on.', 'Gai đuôi có nọc, nhưng nó chỉ dùng khi bị giẫm phải.'],
  moray: ['Giant moray', 'Cá lịch biển'], moray_: ['It keeps opening its mouth to breathe, not to scare you.', 'Há miệng liên tục là để thở, không phải dọa bạn.'],
  dolphin: ['Spinner dolphin', 'Cá heo'], dolphin_: ['Leaps out of the water and spins before it falls back. Go up to the surface and wait.', 'Loài này hay vọt khỏi mặt nước, xoay tít mấy vòng rồi mới rơi xuống. Nổi lên mặt nước mà chờ.'],
  // and places
  'p-arch': ['Stone Arch', 'Vòm Đá'], 'p-arch_': ['The way into the reef. Sunlight falls through it all day.', 'Cổng vào rạn, nắng rơi xuyên qua cả buổi.'],
  'p-cave': ['Sunbeam Cave', 'Hang Cột Nắng'], 'p-cave_': ['Pitch dark, but for one shaft of sun straight down to the sand.', 'Tối om, trừ một cột nắng rọi thẳng xuống nền cát.'],
  'p-blue': ['The Blue', 'Vực Xanh'], 'p-blue_': ['The reef stops here. Ahead there is no bottom.', 'Rạn dừng ở đây. Phía trước không còn đáy.'],
  'p-deep': ['Night Garden', 'Vườn Đêm'], 'p-deep_': ['The sun does not reach this far. Everything here makes its own light.', 'Nắng không xuống tới. Mọi thứ tự sáng lấy.'],
  'p-top': ['The Surface', 'Mặt Biển'], 'p-top_': ['Let go, lie back on the swell and watch the sky.', 'Buông tay, nằm trên sóng mà ngắm trời.'],
  'p-boat': ['Anchored Boat', 'Thuyền Neo'], 'p-boat_': ['The boat that brought you here. After dark it lights its lamps.', 'Con thuyền đưa bạn ra đây. Tối nó thắp đèn.'],
  'p-star': ['Starry Sky', 'Trời Sao'], 'p-star_': ['No city lights this far from shore, so this many stars.', 'Xa bờ không có đèn phố, nên sao dày thế này.'],
  // the reef itself, shown under the depth with the places above
  reef: ['Sunlit Reef', 'Rạn Nắng'],
};
/** The languages to choose from, each by its own name */
export const LANGS = { en: 'English', vi: 'Tiếng Việt' };
const web = typeof document !== 'undefined', KEEP = 'xanhtham.lang', told = [], known = (l) => (Object.hasOwn(LANGS, l) ? l : null);
// ?lang=vi in the address, then what the player chose last time, then what the browser prefers; English for everybody else
function first() { let kept = null; try { kept = localStorage.getItem(KEEP); } catch { /* the browser blocks saving */ } return known(new URLSearchParams(location.search).get('lang')) ?? known(kept) ?? (navigator.languages ?? [navigator.language]).map((l) => l.slice(0, 2).toLowerCase()).find(known) ?? 'en'; }
let lang = web ? first() : 'en'; if (web) document.documentElement.lang = lang;
export const language = () => lang;
/** The words for a key in the language of now; {n} is filled in from o */
export const say = (key, o = {}) => TEXT[key][lang === 'vi' ? 1 : 0].replace(/\{(\w+)\}/g, (_, k) => o[k]);
/** f runs whenever the language changes, to write again what is already on the screen */
export const onLang = (f) => { told.push(f); };
export function setLang(l) { if (!known(l) || l === lang) return; lang = l; document.documentElement.lang = l; try { localStorage.setItem(KEEP, l); } catch { /* never mind */ } for (const f of told) f(); }
