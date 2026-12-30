from dotenv import load_dotenv
load_dotenv()  # 반드시 Agent 실행 전에 호출

import asyncio
import base64
import os
from pathlib import Path
from typing import Literal
from urllib.parse import urljoin, urlparse

from playwright.async_api import async_playwright, Browser, Page, Playwright
from agents import (
    Agent,
    AsyncComputer,
    ComputerTool,
    ModelSettings,
    Runner,
    function_tool,
)

# 모델이 전달하는 키 이름을 Playwright 키 이름으로 매핑
CUA_KEY_TO_PLAYWRIGHT = {
    "ENTER": "Enter",
    "TAB": "Tab",
    "BACKSPACE": "Backspace",
    "ESC": "Escape",
    "SPACE": " ",
    "ARROWUP": "ArrowUp",
    "ARROWDOWN": "ArrowDown",
    "ARROWLEFT": "ArrowLeft",
    "ARROWRIGHT": "ArrowRight",
    "CTRL": "Control",
    "ALT": "Alt",
    "SHIFT": "Shift",
    "CMD": "Meta",
    "PAGEDOWN": "PageDown",
    "PAGE_DOWN": "PageDown",
    "PAGEUP": "PageUp",
    "PAGE_UP": "PageUp",
}

# 브라우저 화면에 가상 마우스 커서를 표시하는 스크립트
CURSOR_INIT_SCRIPT = """
(() => {
    const createCursor = () => {
        if (document.getElementById('pw-virtual-cursor')) return;
        const cursor = document.createElement('div');
        cursor.id = 'pw-virtual-cursor';
        Object.assign(cursor.style, {
            position: 'fixed',
            top: '0px',
            left: '0px',
            width: '18px',
            height: '18px',
            borderRadius: '50%',
            background: 'rgba(255, 50, 50, 0.75)',
            border: '2px solid white',
            boxShadow: '0 0 6px rgba(0, 0, 0, 0.5)',
            transform: 'translate(-50%, -50%)',
            pointerEvents: 'none',
            zIndex: '2147483647',
            transition: 'transform 0.08s ease-out, background 0.08s',
        });
        document.body.appendChild(cursor);

        document.addEventListener('mousemove', (e) => {
            cursor.style.left = e.clientX + 'px';
            cursor.style.top = e.clientY + 'px';
        }, true);

        document.addEventListener('mousedown', () => {
            cursor.style.transform = 'translate(-50%, -50%) scale(1.6)';
            cursor.style.background = 'rgba(0, 150, 255, 0.85)';
        }, true);

        document.addEventListener('mouseup', () => {
            cursor.style.transform = 'translate(-50%, -50%) scale(1)';
            cursor.style.background = 'rgba(255, 50, 50, 0.75)';
        }, true);
    };

    if (document.body) createCursor();
    else window.addEventListener('DOMContentLoaded', createCursor);
})();
"""


class LocalPlaywrightComputer(AsyncComputer):
    """Playwright 기반 로컬 브라우저 제어 구현체"""

    def __init__(self, start_url: str = "https://www.wikipedia.org", headless: bool = False):
        self.start_url = start_url
        self.headless = headless
        self._playwright: Playwright | None = None
        self._browser: Browser | None = None
        self._page: Page | None = None

    @property
    def environment(self) -> Literal["browser", "mac", "windows", "ubuntu"]:
        return "browser"

    @property
    def dimensions(self) -> tuple[int, int]:
        return (1280, 800)

    async def __aenter__(self):
        self._playwright = await async_playwright().start()
        width, height = self.dimensions
        self._browser = await self._playwright.chromium.launch(
            headless=self.headless,
            slow_mo=250,  # 동작 과정을 눈으로 보기 쉽도록 지연 추가
            args=[f"--window-size={width},{height}"],
        )
        context = await self._browser.new_context(viewport={"width": width, "height": height})
        await context.add_init_script(CURSOR_INIT_SCRIPT)
        self._page = await context.new_page()
        await self._page.goto(self.start_url)
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        if self._browser:
            await self._browser.close()
        if self._playwright:
            await self._playwright.stop()

    async def screenshot(self) -> str:
        """현재 화면을 PNG로 캡처해 Base64 문자열로 반환"""
        png_bytes = await self._page.screenshot(full_page=False)
        return base64.b64encode(png_bytes).decode("utf-8")

    async def click(self, x: int, y: int, button: str = "left") -> None:
        if button == "back":
            await self._page.go_back()
        elif button == "forward":
            await self._page.go_forward()
        else:
            mapped = "middle" if button == "wheel" else (button if button in ("left", "right", "middle") else "left")
            await self._page.mouse.move(x, y, steps=15)
            await self._page.mouse.click(x, y, button=mapped)

    async def double_click(self, x: int, y: int) -> None:
        await self._page.mouse.move(x, y, steps=15)
        await self._page.mouse.dblclick(x, y)

    async def scroll(self, x: int, y: int, scroll_x: int, scroll_y: int) -> None:
        await self._page.mouse.move(x, y, steps=10)
        await self._page.evaluate(f"window.scrollBy({scroll_x}, {scroll_y})")

    async def type(self, text: str) -> None:
        await self._page.keyboard.type(text)

    async def wait(self) -> None:
        await asyncio.sleep(1)

    async def move(self, x: int, y: int) -> None:
        await self._page.mouse.move(x, y, steps=15)

    async def keypress(self, keys: list[str]) -> None:
        mapped_keys = [CUA_KEY_TO_PLAYWRIGHT.get(k.upper(), k) for k in keys]
        for key in mapped_keys:
            await self._page.keyboard.down(key)
        for key in reversed(mapped_keys):
            await self._page.keyboard.up(key)

    async def drag(self, path: list[tuple[int, int]]) -> None:
        if not path:
            return
        start_x, start_y = path[0]
        await self._page.mouse.move(start_x, start_y, steps=10)
        await self._page.mouse.down()
        for x, y in path[1:]:
            await self._page.mouse.move(x, y, steps=5)
        await self._page.mouse.up()

    async def save_page_images(self, save_dir: str = "wiki_images", max_images: int = 5) -> list[str]:
        """현재 페이지의 위키백과 본문/정보상자 이미지를 로컬에 저장"""
        if not self._page:
            return []

        output_dir = Path(save_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        img_urls: list[str] = await self._page.evaluate(
            """() => {
                const imgs = Array.from(document.querySelectorAll('.infobox img, .mw-parser-output figure img'));
                return imgs
                    .filter(img => img.naturalWidth >= 100 && img.naturalHeight >= 100)
                    .map(img => img.getAttribute('src'))
                    .filter(Boolean);
            }"""
        )

        saved_paths: list[str] = []
        seen: set[str] = set()

        for raw_url in img_urls:
            if len(saved_paths) >= max_images:
                break

            full_url = urljoin(self._page.url, raw_url)
            if full_url in seen:
                continue
            seen.add(full_url)

            response = await self._page.request.get(full_url)
            if not response.ok:
                continue

            filename = os.path.basename(urlparse(full_url).path) or f"image_{len(saved_paths) + 1}.png"
            file_path = output_dir / filename
            file_path.write_bytes(await response.body())
            saved_paths.append(str(file_path))

        return saved_paths
    
    async def goto(self, url: str) -> str:
        """주소창에 URL을 입력하는 것처럼 지정된 웹페이지로 직접 이동"""
        if not self._page:
            return "브라우저 페이지가 열려 있지 않습니다."

        if not url.startswith(("http://", "https://")):
            url = "https://" + url

        await self._page.goto(url, wait_until="domcontentloaded")
        return f"{self._page.url} 로 이동했습니다."

    
    


def on_safety_check(check) -> bool:
    """민감한 작업 감지 시 터미널에서 사용자 승인 요청"""
    print(f"\n[안전 확인 요청] {check}")
    answer = input("진행하시겠습니까? (y/n): ").strip().lower()
    return answer == "y"


async def main():
    async with LocalPlaywrightComputer(
        start_url="https://www.google.com",
        headless=False,
    ) as computer:
        @function_tool
        async def save_wikipedia_images(save_dir: str = "wiki_images", max_images: int = 5) -> str:
            """현재 브라우저에 열려 있는 문서의 이미지를 로컬 폴더에 저장합니다."""
            saved = await computer.save_page_images(save_dir=save_dir, max_images=max_images)
            if not saved:
                return "저장할 만한 이미지를 찾지 못했습니다."
            return f"총 {len(saved)}개의 이미지를 저장했습니다:\n" + "\n".join(saved)

        @function_tool
        async def goto_url(url: str) -> str:
            """브라우저 주소창에 URL을 입력해 해당 웹사이트로 직접 이동합니다. (예: https://ko.wikipedia.org)"""
            return await computer.goto(url)

        agent = Agent(
            name="Browser Automation Agent",
            instructions=(
                "당신은 웹 브라우저를 직접 조작해 정보를 찾는 에이전트입니다. "
                "다른 웹사이트로 이동할 때는 절대 Google이나 검색창을 사용하지 말고, "
                "반드시 goto_url 도구를 호출해 URL로 직접 이동하세요. "
                "목적지 사이트에 도착한 뒤에만 화면을 보고 클릭, 입력, 스크롤을 수행하세요."
            ),
            model="gpt-5.6-luna",
            tools=[
                ComputerTool(
                    computer=computer,
                    on_safety_check=on_safety_check,
                ),
                save_wikipedia_images,
                goto_url,
            ],
            model_settings=ModelSettings(truncation="auto"),
        )

        result = await Runner.run(
            agent,
            "spotify 에 접속해서 현재 유행하는 노래 10가지를 알려줘",
            max_turns=15,
        )
        print("\n=== 최종 결과 ===")
        print(result.final_output)


if __name__ == "__main__":
    asyncio.run(main())