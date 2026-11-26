import React from 'react';

type Props = { children: React.ReactNode };
type State = { error: Error | null };

export class AppErrorBoundary extends React.Component<Props, State> {
  state: State = { error: null };

  static getDerivedStateFromError(error: Error): State {
    return { error };
  }

  render() {
    if (this.state.error) {
      return (
        <div className="min-h-screen bg-mx-bg text-mx-text flex flex-col items-center justify-center p-8 gap-4">
          <h1 className="text-lg font-heading font-bold">MARINeX failed to render</h1>
          <p className="text-xs font-mono text-mx-muted max-w-lg text-center">{this.state.error.message}</p>
          <button
            type="button"
            className="mx-btn-primary"
            onClick={() => {
              this.setState({ error: null });
              window.location.href = '/';
            }}
          >
            Reload
          </button>
        </div>
      );
    }
    return this.props.children;
  }
}
