"""
Block Trades — Paradex.

Paradex block-trade tape (trade_type=BLOCK_TRADE, public, no auth) for BTC, ETH,
SOL and HYPE options.  Same page layout as 02_Block_Trades_-_Deribit.py; all
logic lives in lib/paradex.py (fetch + normalise) and lib/block_flow.py
(analytics, charts, Telegram, page renderer).
"""

try:
    import sys
    from pathlib import Path
    sys.path.insert(0, str(Path(__file__).parent.parent))

    from lib import blast, block_flow, freshness, own_trades, paradex

    # Pick up a changed lib.block_flow / lib.blast after a Cloud redeploy (old code
    # stays in memory otherwise, and the Home chart blast hook would be missing).
    freshness.reload_if_changed(own_trades, paradex, blast, block_flow)

    block_flow.render_page(paradex.VENUE)
finally:
    # Memory: hand freed heap back to the OS after every run of this page (25 Dec 2026).
    from lib import data_hub as _mem_hub
    from lib import freshness as _mem_freshness
    _mem_freshness.reload_if_changed(_mem_hub)
    _mem_hub.reclaim_memory(globals())
