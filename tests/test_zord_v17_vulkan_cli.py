"""Check real checkpoint dispatch without opening any real checkpoint."""
from __future__ import annotations

import subprocess
import sys
import textwrap

import pytest


@pytest.mark.parametrize(
    ("selector", "loader"),
    [("--megazord-dir", "load_vulkan_megazord_qwen4"),
     ("--qwen4-exl3-dir", "load_vulkan_qwen4_exl3"),
     ("--deepseek-exl3-dir", "load_vulkan_deepseek_exl3")],
)
def test_native_real_cli_dispatch_without_mlx(selector, loader, tmp_path):
    code = textwrap.dedent("""
        import sys
        sys.modules['mlx'] = sys.modules['mlx_lm'] = None
        from zord_engine import bench, server, vulkan_loader

        path, selector, name = sys.argv[1:]
        qwen = selector != '--deepseek-exl3-dir'
        kwargs = {'kv_bits': 4}
        if qwen:
            kwargs.update(ple_hple_path='test.hple', dense_bits=4)
        seen = []

        class Runtime:
            model_name = 'tiny-native'
            vocab_size = 16
            eos_token_id = 0

            def close(self):
                seen.append('close')

        def load(root, **options):
            assert root == path and options == kwargs, (root, options)
            seen.append('load')
            return Runtime()

        setattr(vulkan_loader, name, load)
        argv = ['--backend', 'vulkan-native', selector, path, '--kv-bits', '4',
                '--prefill-chunk', '3', '--speculative', 'prompt_lookup']
        if qwen:
            argv += ['--hple', 'test.hple', '--dense-bits', '4']

        def check(rt, options, backend, *, synthetic):
            assert rt.prefill_chunk_size == 3 and not synthetic and backend == 'vulkan-native'
            assert options.prefix_cache
            spec = bench._build_bench_spec(rt, options, synthetic=False)
            assert spec.runtime is rt and spec.adaptive_k and spec.batched_verify
            rt.close()
            return {'backend': backend}

        def tokenizer(root):
            assert root == path
            return 'synthetic tokenizer stand-in'

        class HTTP:
            def serve_forever(self):
                seen.append('serve')
            def stop(self):
                seen.append('stop')

        def serve(rt, **options):
            assert rt.prefill_chunk_size == 3
            assert options['tokenizer'] == 'synthetic tokenizer stand-in'
            assert options['prefix_cache_max_entries'] == 2
            assert options['speculative_decoder'].runtime is rt
            assert not options['allow_local_media']
            return HTTP()

        bench._benchmark_runtime = check
        server.create_server = serve
        server.load_hf_tokenizer = tokenizer
        assert bench.main(argv + ['--prefix-cache', '--format', 'json']) == {'backend': 'vulkan-native'}
        server.main(argv + ['--prefix-cache-size', '2'])
        assert seen == ['load', 'close', 'load', 'serve', 'stop', 'close']
        assert sys.modules['mlx'] is None
        assert not any(key.startswith('mlx.') for key in sys.modules)
    """)
    result = subprocess.run([sys.executable, "-c", code, str(tmp_path), selector, loader],
                            capture_output=True, text=True, timeout=30)
    assert result.returncode == 0, result.stdout + result.stderr


@pytest.mark.parametrize("argv", [["--synthetic", "--megazord-dir", "unused"],
                                 ["--synthetic", "--speculative", "mtp"],
                                 ["--deepseek-exl3-dir", "unused", "--vision-model-dir", "unused"],
                                 ["--megazord-dir", "unused", "--kv-hayate", "k4v2"]])
def test_unsupported_native_cli_combinations_fail_before_loading(argv):
    from zord_engine.server import main

    with pytest.raises(SystemExit) as exc:
        main(["--backend", "vulkan-native", *argv])
    assert exc.value.code == 2
