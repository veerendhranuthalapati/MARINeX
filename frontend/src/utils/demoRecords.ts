import { MarineXApi } from '../services/api';
import { Incident } from '../types';

export function isDemoScenario(scenario?: string | null): boolean {
  return (scenario ?? '').trim().toUpperCase() === 'DEMO';
}

export async function loadDemoSlickIds(incidents: Incident[]): Promise<Set<string>> {
  const demoIncidents = incidents.filter((incident) => isDemoScenario(incident.scenario));
  const details = await Promise.all(
    demoIncidents.map((incident) => MarineXApi.getIncident(incident.id).catch(() => null))
  );
  const slickIds = new Set<string>();
  for (const detail of details) {
    for (const slick of detail?.slicks ?? []) {
      if (slick.id) slickIds.add(slick.id);
    }
  }
  return slickIds;
}
