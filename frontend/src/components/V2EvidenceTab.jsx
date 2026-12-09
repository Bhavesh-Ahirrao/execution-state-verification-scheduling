import React, { useState } from 'react';
import news from '../../../evidence/follow-up/ag-news/summary.json';
import speech from '../../../evidence/follow-up/fsdd-spectral/summary.json';
import ecg from '../../../evidence/follow-up/ecg5000/summary.json';

const results = import.meta.glob('../../../evidence/follow-up/cifar10/locked-evaluation.json', {
  eager: true,
  import: 'default',
});
const cifar = Object.values(results)[0];

const pilots = {
  news: { label: 'AG News text', data: news },
  speech: { label: 'FSDD spoken digits', data: speech },
  ecg: { label: 'ECG5000 time series', data: ecg },
};

const percent = (value) => value == null ? '—' : `${(value * 100).toFixed(1)}%`;
const count = (value) => value.toLocaleString();

function CampaignTable({ campaign }) {
  return (
    <>
      <p>
        Independent CIFAR-10 campaign with {count(campaign.test_counts.inputs)} inputs.
        Replay cost excludes feature extraction and scoring.
      </p>
      <div className="table-wrapper">
        <table>
          <thead>
            <tr>
              <th scope="col">Policy</th>
              <th scope="col">Verified</th>
              <th scope="col">Replay cost</th>
              <th scope="col">Weighted residual harm</th>
              <th scope="col">Observed harms missed</th>
            </tr>
          </thead>
          <tbody>
            {Object.entries(campaign.policies).map(([policy, { overall }]) => (
              <tr key={policy}>
                <th scope="row">
                  {{ verify_all: 'Verify all', static: 'Static features', pre_injection: 'Static and clean-state features' }[policy]}
                </th>
                <td>{percent(overall.verification_rate)}</td>
                <td>{percent(overall.weighted_cost_fraction)}</td>
                <td>{percent(overall.residual_harm)}</td>
                <td>{count(overall.missed_harms)} / {count(overall.harm_events)}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </>
  );
}

export default function V2EvidenceTab() {
  const [selected, setSelected] = useState('news');
  const pilot = pilots[selected]?.data;
  return (
    <section aria-label="Version 2 evidence">
      <label>
        Campaign{' '}
        <select value={selected} onChange={(event) => setSelected(event.target.value)}>
          {Object.entries(pilots).map(([id, { label }]) => (
            <option key={id} value={id}>{label}</option>
          ))}
          {cifar && <option value="cifar">Independent CIFAR-10</option>}
        </select>
      </label>
      {pilot && (
        <>
          <p>
            CPU pilot across two disjoint sets of held-out inputs.
            Replay matches use a trusted reference execution.
          </p>
          <div className="table-wrapper">
            <table>
              <thead>
                <tr>
                  <th scope="col">Clean accuracy</th>
                  <th scope="col">Held-out inputs</th>
                  <th scope="col">Injections</th>
                  <th scope="col">Observed harms</th>
                  <th scope="col">Replay matches</th>
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>{percent(pilot.heldout_clean_accuracy)}</td>
                  <td>{count(pilot.heldout_rows)}</td>
                  <td>{count(pilot.injections)}</td>
                  <td>{count(pilot.harms)}</td>
                  <td>{count(pilot.replay_matches)}</td>
                </tr>
              </tbody>
            </table>
          </div>
        </>
      )}
      {selected === 'cifar' && cifar && <CampaignTable campaign={cifar} />}
    </section>
  );
}
