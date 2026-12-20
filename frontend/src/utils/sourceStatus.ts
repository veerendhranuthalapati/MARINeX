export type SourceTone = 'ready' | 'auth' | 'link' | 'unchecked' | 'error' | 'unavailable' | 'access';

export type SourceView = {
  tone: SourceTone;
  label: string;
  group: string;
};

type SourceLike = {
  availability_status?: string;
  integration_status?: string;
  authentication_required?: boolean;
  connectivity_tested?: boolean;
  last_error?: string | null;
};

export function describeSource(source: SourceLike, probed: boolean): SourceView {
  const integration = source.integration_status || '';
  const availability = source.availability_status || '';

  if (availability === 'OK') {
    return { tone: 'ready', label: 'Ready', group: 'Ready' };
  }
  if (availability === 'ERROR' || source.last_error) {
    if (integration === 'IMPLEMENTED_BUT_AUTHENTICATION_REQUIRED') {
      return { tone: 'auth', label: 'Needs authentication', group: 'Needs authentication' };
    }
    return { tone: 'error', label: 'Check failed', group: 'Check failed' };
  }
  if (integration === 'EXTERNAL_RESEARCH_LINK_ONLY') {
    return { tone: 'link', label: 'Link only', group: 'Link only' };
  }
  if (integration === 'IMPLEMENTED_BUT_AUTHENTICATION_REQUIRED') {
    return { tone: 'auth', label: 'Needs authentication', group: 'Needs authentication' };
  }
  if (integration === 'NOT_AVAILABLE_OR_NOT_SUPPORTED') {
    return { tone: 'unavailable', label: 'Not available', group: 'Not available' };
  }
  if (integration === 'IMPLEMENTED_BUT_PROVIDER_ACCESS_REQUIRED') {
    return { tone: 'access', label: 'Needs provider access', group: 'Needs provider access' };
  }
  if (!probed || !source.connectivity_tested || availability === 'UNKNOWN') {
    return { tone: 'unchecked', label: 'Not checked yet', group: 'Not checked yet' };
  }
  return { tone: 'unchecked', label: 'Not checked yet', group: 'Not checked yet' };
}

export const SOURCE_GROUP_ORDER = [
  'Ready',
  'Needs authentication',
  'Needs provider access',
  'Link only',
  'Not checked yet',
  'Check failed',
  'Not available',
];
