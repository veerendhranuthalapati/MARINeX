import { useCallback, useEffect, useState } from 'react';
import { MarineXApi } from '../services/api';

export type ConnectionStatus = 'checking' | 'connected' | 'disconnected';

export function useApiConnection() {
  const [status, setStatus] = useState<ConnectionStatus>('checking');

  const refresh = useCallback(async () => {
    try {
      await MarineXApi.checkHealth();
      setStatus('connected');
      return true;
    } catch {
      setStatus('disconnected');
      return false;
    }
  }, []);

  useEffect(() => {
    void refresh();
    const id = window.setInterval(() => {
      void refresh();
    }, 20000);
    return () => window.clearInterval(id);
  }, [refresh]);

  return { status, refresh };
}
