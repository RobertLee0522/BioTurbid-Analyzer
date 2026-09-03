"""一次性腳本：產生 app_icon.ico（燒杯 + 濁度漸層造型），供啟動捷徑與啟動畫面使用。"""
from PIL import Image, ImageDraw

def make_image(size):
    img = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    # 背景圓形（深藍 → 青綠 漸層感，用同心圓模擬）
    pad = int(size * 0.04)
    for i in range(pad, size - pad):
        pass  # 保留：純色底更乾淨，漸層改用 flask 內部液體表現

    d.ellipse([pad, pad, size - pad, size - pad], fill=(20, 30, 48, 255))

    # 燒杯外形
    cx = size / 2
    top_w = size * 0.30
    bot_w = size * 0.46
    neck_top = size * 0.24
    body_bottom = size * 0.80

    flask = [
        (cx - top_w / 2, neck_top),
        (cx + top_w / 2, neck_top),
        (cx + bot_w / 2, body_bottom),
        (cx - bot_w / 2, body_bottom),
    ]
    d.polygon(flask, fill=(235, 240, 245, 255), outline=(255, 255, 255, 255))

    # 燒杯口沿
    lip_h = size * 0.035
    d.rectangle([cx - top_w / 2 - size * 0.02, neck_top - lip_h,
                 cx + top_w / 2 + size * 0.02, neck_top + lip_h * 0.4],
                fill=(255, 255, 255, 255))

    # 液體（用漸層色塊表示濁度：綠→黃→紅 分級意象，這裡用主色青綠）
    liquid_top = size * 0.50
    liquid = [
        (cx - top_w / 2 * 0.85, liquid_top),
        (cx + top_w / 2 * 0.85, liquid_top),
        (cx + bot_w / 2 * 0.92, body_bottom - size * 0.02),
        (cx - bot_w / 2 * 0.92, body_bottom - size * 0.02),
    ]
    d.polygon(liquid, fill=(64, 196, 180, 255))

    # 液面反光線
    d.line([(cx - top_w / 2 * 0.8, liquid_top + size * 0.01),
            (cx + top_w / 2 * 0.8, liquid_top + size * 0.01)],
           fill=(255, 255, 255, 160), width=max(1, int(size * 0.01)))

    # 底部圓角（用小圓弧覆蓋銳角）
    d.rounded_rectangle([cx - bot_w / 2, body_bottom - size * 0.06,
                          cx + bot_w / 2, body_bottom + size * 0.02],
                         radius=size * 0.03, fill=(235, 240, 245, 255))
    d.polygon(liquid, fill=(64, 196, 180, 255))  # 重疊修飾液體覆蓋圓角

    return img

sizes = [16, 24, 32, 48, 64, 128, 256]
images = [make_image(s) for s in sizes]
images[-1].save("assets/app_icon.ico", format="ICO", sizes=[(s, s) for s in sizes])
print("icon saved")
