"""ステップ 1: 手書きのエージェントループと read_file ツール。

使い方:
    uv run step1_loop.py
    > pyproject.toml と config.py を読んで、このプロジェクトを要約して

ハーネスの最小形はこの 3 つ:
    1. ツール定義      モデルに「何ができるか」を伝える(TOOLS)
    2. ツール実行      モデルの要求を実際に実行して結果を返す(run_tool)
    3. ループ          stop_reason が "tool_use" の間、1 と 2 を繰り返す(run_turn)
"""

from pathlib import Path

import anthropic

from config import REQUEST

SYSTEM = "あなたはコーディングを手伝うアシスタントです。ファイルの内容は推測せず、read_file で確認してから答えてください。"

# 1 回のユーザー入力に対してモデルを呼ぶ回数の上限。暴走時の安全弁。
MAX_ITERATIONS = 20

# ツール結果の上限。巨大なファイルでコンテキストを埋めないため(ステップ 2 で作り込む)。
MAX_RESULT_CHARS = 50_000

TOOLS = [
    {
        "name": "read_file",
        "description": "テキストファイルを読んで内容を返す。path は作業ディレクトリからの相対パスか絶対パス。",
        "input_schema": {
            "type": "object",
            "properties": {
                "path": {"type": "string", "description": "読みたいファイルのパス"},
            },
            "required": ["path"],
            "additionalProperties": False,
        },
        # ストリーミング時にツール入力を逐次受け取る。入力の検証は自分で行う(run_tool 参照)。
        "eager_input_streaming": True,
    }
]


def read_file(path: str) -> str:
    text = Path(path).read_text(encoding="utf-8")
    if len(text) > MAX_RESULT_CHARS:
        omitted = len(text) - MAX_RESULT_CHARS
        text = text[:MAX_RESULT_CHARS] + f"\n...(残り {omitted} 文字を省略)"
    return text


def run_tool(block) -> dict:
    """tool_use ブロック 1 個を実行し、対応する tool_result ブロックを返す。

    失敗しても例外は投げず、is_error 付きの結果を返す。
    モデルはエラー文を読んで次の手を決めるので、何が悪くて何をすべきかを書く。
    """
    result = {"type": "tool_result", "tool_use_id": block.id}
    try:
        if block.name != "read_file":
            raise ValueError(f"未知のツール: {block.name}。使えるのは read_file のみ。")
        path = block.input.get("path") if isinstance(block.input, dict) else None
        if not isinstance(path, str) or not path:
            raise ValueError("入力が不正: 文字列の 'path' が必要。")
        result["content"] = read_file(path)
    except FileNotFoundError:
        result |= {"content": f"ファイルが見つからない: {path}。パスを確認して。", "is_error": True}
    except UnicodeDecodeError:
        result |= {"content": f"テキストとして読めない(バイナリの可能性): {path}", "is_error": True}
    except (ValueError, OSError) as error:
        result |= {"content": str(error), "is_error": True}

    status = "error" if result.get("is_error") else "ok"
    print(f"\n  [tool] {block.name}({block.input}) -> {status}")
    return result


def run_turn(client: anthropic.Anthropic, messages: list) -> None:
    """ユーザー入力 1 回分。モデルがツールを使い終えるまでループする。

    messages は追記するだけで、過去の要素は書き換えない。
    これがステップ 4(キャッシュと思考ブロックの保持)の前提になる。
    """
    for _ in range(MAX_ITERATIONS):
        with client.beta.messages.stream(
            **REQUEST,
            system=SYSTEM,
            tools=TOOLS,
            messages=messages,
        ) as stream:
            for text in stream.text_stream:
                print(text, end="", flush=True)
            response = stream.get_final_message()

        # テキストだけでなく content 全体(thinking や tool_use を含む)をそのまま戻す。
        messages.append({"role": "assistant", "content": response.content})

        if response.stop_reason != "tool_use":
            if response.stop_reason == "max_tokens":
                print("\n[出力が max_tokens に達して途中で切れました]")
            elif response.stop_reason == "refusal":
                print("\n[モデルがこの依頼を断りました]")
            print()
            return

        # 並列に呼ばれたツールの結果は、必ず 1 つの user メッセージにまとめて返す。
        tool_uses = [block for block in response.content if block.type == "tool_use"]
        messages.append({"role": "user", "content": [run_tool(block) for block in tool_uses]})

    print(f"\n[{MAX_ITERATIONS} 回呼んでも終わらなかったので打ち切りました]")


def main() -> None:
    client = anthropic.Anthropic()
    messages: list = []
    print("終了は Ctrl-D か空行。")
    while True:
        try:
            user_input = input("> ").strip()
        except EOFError:
            break
        if not user_input:
            break
        messages.append({"role": "user", "content": user_input})
        try:
            run_turn(client, messages)
        except anthropic.AuthenticationError:
            print("認証に失敗しました。README の「認証」を確認してください。")
            break
        except anthropic.RateLimitError:
            print("レート制限に達しました。少し待ってから続けてください。")
        except anthropic.APIStatusError as error:
            print(f"API エラー {error.status_code}: {error.message}")
            break
        except anthropic.APIConnectionError:
            print("API に接続できませんでした。ネットワークを確認してください。")
            break


if __name__ == "__main__":
    main()
