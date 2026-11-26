"""Attach the existing owned L4 to the verified cache-only resume driver."""
import argparse
import json
from pathlib import Path
import time

import launch


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--previous-campaign', required=True, type=Path)
    parser.add_argument('--campaign-dir', required=True, type=Path)
    parser.add_argument('--repo', type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    previous = json.loads((args.previous_campaign / 'launch_state.json').read_text())
    if not previous.get('owned_session'):
        raise ValueError('Original ownership record is required')
    args.campaign_dir.mkdir(parents=True, exist_ok=True)
    state_path = args.campaign_dir / 'launch_state.json'
    if not state_path.exists():
        state = {key: previous[key] for key in ('session', 'owned_session', 'allocation_requested_at', 'allocated_at')}
        state.update(started_at=time.time(), previous_campaign=str(args.previous_campaign.resolve()),
                     operational_mode='verified_cache_only_resume')
        state_path.write_text(json.dumps(state, indent=2))
    settings = argparse.Namespace(repo=args.repo, campaign_dir=args.campaign_dir,
                                  session=previous['session'], colab='colab', monitor_timeout=30*3600,
                                  training_entrypoint=args.repo/'tools/colab/run_cached_resume.py')
    controller = launch.Launcher(settings)
    try:
        controller.allocate()  # Reconcile the recorded runtime; never allocate a replacement here.
        controller.start_watchdog()
        if not controller.state.get('training_submitted_at'):
            controller.start_training()
        controller.monitor()
    except BaseException as error:
        controller.update(status='failed', phase='failed', error=repr(error))
        controller.cleanup_failure()
        raise
    finally:
        controller.closed.set()
        controller.heartbeat.join(timeout=2)


if __name__ == '__main__':
    main()
