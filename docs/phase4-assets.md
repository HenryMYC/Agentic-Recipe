# 知味厨房的插画与界面截图

[餐食图集](../src/agentic_recipe/recipe_agent_v3/recipe_agent/web/kitchen.png) 由内置 `image_gen` 工具生成。尺寸 1254 × 1254，透明 PNG。四个象限由 CSS 定位显示，依次为主视觉、查菜谱、配菜单与换食材。插画只用于导航，菜谱详情不将它作为检索到的实物图片或证据。界面图标来自 [HTML](../src/agentic_recipe/recipe_agent_v3/recipe_agent/web/index.html) 内的自绘 SVG。

[截图](demo/phase4/)由 [Playwright 验收脚本](../scripts/check_web.py) 在本机 Chrome 中采集，使用自写菜谱库。追踪编号和延迟取自当次运行。

## 最终生成提示词

```text
Use case: illustration-story. A single square game-like CSS sprite atlas for a high-end Chinese personal cooking assistant website, genuine transparent background. Exactly four separate cutout food illustrations on a strict 2 by 2 grid, no lines, frames, tiles, text, letters or watermarks. Center each illustration precisely in its own square quadrant, entirely within its own cell, optically equal sizes, empty padding at each edge and center cross. Top left: a beautiful squat glossy deep teal-green enamel dutch oven, lid tilted open behind, golden handles, steam curling above colorful soup with tomato wedges, mushrooms, leafy bok choy, wooden ladle sticking out, loose little tomato and leaves by the base. Top right: a white blue-rimmed plate piled with golden fluffy Chinese tomato scrambled eggs and spring onion. Bottom left: a small group of two dishes, steaming rice bowl and a plate of glazed roast chicken wings and leafy greens. Bottom right: a delicious smashed cucumber salad, glossy cucumber chunks dotted with red chili slices, sesame and garlic in an ivory ceramic bowl with wooden chopsticks. Delightful detailed gouache Chinese cookbook illustration with confident fine warm ink outlines, richly saturated painterly highlights, vivid vermilion, yellow ochre and jade greens, tactile brush strokes, bright natural light, minimal grounding shadows. Same slightly elevated three-quarter perspective in all quadrants. Keep everything separate, legible even at small sizes.
```
