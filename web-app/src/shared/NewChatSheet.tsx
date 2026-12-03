// Shared "New chat" picker (Project -> Harness -> Model -> Effort) backed by synced AgentSettings.
import { observer } from "mobx-react-lite";
import { useEffect, useMemo, useState } from "react";
import type { AgentSettingsVS, CatalogBackend, CatalogModel, CatalogProvider } from "./entities";
import type { CreateSessionOptions } from "./rpcClient";

const CUSTOM_WORKSPACE = "__custom__";

export interface NewChatSheetProps {
  settings: AgentSettingsVS | null;
  rpcReady: boolean;
  busy?: boolean;
  error?: string;
  onCreate: (opts: CreateSessionOptions) => Promise<void> | void;
  onCancel?: () => void;
}

function resolveBackend(backends: CatalogBackend[], preferred: string): CatalogBackend | null {
  if (backends.length === 0) return null;
  return backends.find((b) => b.name === preferred) ?? backends[0];
}

function resolveProvider(providers: CatalogProvider[], preferred: string): CatalogProvider | null {
  if (providers.length === 0) return null;
  return providers.find((p) => p.id === preferred) ?? providers[0];
}

function resolveModel(models: CatalogModel[], preferred: string): CatalogModel | null {
  if (models.length === 0) return null;
  return models.find((m) => m.slug === preferred) ?? models[0];
}

export const NewChatSheet = observer(function NewChatSheet({
  settings,
  rpcReady,
  busy = false,
  error = "",
  onCreate,
  onCancel,
}: NewChatSheetProps) {
  const catalog = settings?.catalog ?? { backends: [] };
  const backends = catalog.backends;

  const [dirty, setDirty] = useState(false);
  const [backendName, setBackendName] = useState(settings?.default_backend ?? "");
  const [providerId, setProviderId] = useState(settings?.default_provider ?? "");
  const [modelSlug, setModelSlug] = useState(settings?.default_model ?? "");
  const [effortValue, setEffortValue] = useState(settings?.default_effort ?? "");
  const [workspaceChoice, setWorkspaceChoice] = useState(settings?.default_workspace ?? "");
  const [customPath, setCustomPath] = useState("");

  // Keep selections aligned with synced defaults until the user explicitly edits fields.
  const syncedKey = settings
    ? `${settings.default_backend}|${settings.default_provider}|${settings.default_model}|${settings.default_effort}|${settings.default_workspace}|${settings.catalog_json.length}`
    : "";

  useEffect(() => {
    if (dirty || !settings) return;
    setBackendName(settings.default_backend);
    setProviderId(settings.default_provider);
    setModelSlug(settings.default_model);
    setEffortValue(settings.default_effort);
    const activeBackend = resolveBackend(settings.catalog.backends, settings.default_backend);
    const projects = activeBackend?.projects ?? [];
    const matched = projects.find((p) => p.workspaceRoot === settings.default_workspace);
    if (matched) {
      setWorkspaceChoice(matched.workspaceRoot);
      setCustomPath("");
    } else if (projects.length > 0 && !settings.default_workspace) {
      setWorkspaceChoice(projects[0].workspaceRoot);
      setCustomPath("");
    } else if (projects.length > 0 && settings.default_workspace) {
      setWorkspaceChoice(CUSTOM_WORKSPACE);
      setCustomPath(settings.default_workspace);
    } else {
      setWorkspaceChoice(CUSTOM_WORKSPACE);
      setCustomPath(settings.default_workspace);
    }
  }, [dirty, syncedKey, settings]);

  const activeBackend = useMemo(
    () => resolveBackend(backends, backendName),
    [backends, backendName],
  );
  const providers = activeBackend?.providers ?? [];
  const projects = activeBackend?.projects ?? [];

  const activeProvider = useMemo(
    () => resolveProvider(providers, providerId),
    [providers, providerId],
  );
  const models = activeProvider?.models ?? [];

  const activeModel = useMemo(
    () => resolveModel(models, modelSlug),
    [models, modelSlug],
  );
  const effortDesc = activeModel?.effort ?? null;

  const activeEffort = useMemo(() => {
    if (!effortDesc) return "";
    if (effortDesc.values.some((v) => v.id === effortValue)) return effortValue;
    return effortDesc.defaultValue;
  }, [effortDesc, effortValue]);

  const effectiveWorkspace =
    projects.length > 0 && workspaceChoice !== CUSTOM_WORKSPACE
      ? (projects.find((p) => p.workspaceRoot === workspaceChoice)?.workspaceRoot ??
        projects[0].workspaceRoot)
      : customPath.trim();

  const handleSelectProvider = (nextId: string) => {
    setDirty(true);
    setProviderId(nextId);
    const nextProv = providers.find((p) => p.id === nextId);
    const nextModel = nextProv?.models[0] ?? null;
    setModelSlug(nextModel?.slug ?? "");
    setEffortValue(nextModel?.effort?.defaultValue ?? "");
  };

  const handleSelectModel = (nextSlug: string) => {
    setDirty(true);
    setModelSlug(nextSlug);
    const nextModel = models.find((m) => m.slug === nextSlug);
    if (nextModel?.effort) {
      const keepExisting = nextModel.effort.values.some((v) => v.id === activeEffort);
      setEffortValue(keepExisting ? activeEffort : nextModel.effort.defaultValue);
    } else {
      setEffortValue("");
    }
  };

  const handleSubmit = () => {
    if (!rpcReady || busy || !effectiveWorkspace) return;
    void onCreate({
      workingDirectory: effectiveWorkspace,
      backend: activeBackend?.name || undefined,
      provider: activeProvider?.id || undefined,
      model: activeModel?.slug || undefined,
      effortOptionId: effortDesc && activeEffort ? effortDesc.id : undefined,
      effort: effortDesc && activeEffort ? activeEffort : undefined,
    });
  };

  return (
    <section className="card new-chat-sheet">
      <div className="new-chat-header">
        <strong>New chat</strong>
        {onCancel && (
          <button type="button" className="ghost" onClick={onCancel} disabled={busy}>
            Close
          </button>
        )}
      </div>

      {backends.length > 1 && (
        <div className="new-chat-field">
          <label className="new-chat-label">Host</label>
          <div className="new-chat-chips">
            {backends.map((b) => (
              <button
                key={b.name}
                type="button"
                className={`chip ${activeBackend?.name === b.name ? "chosen" : ""}`}
                disabled={busy}
                onClick={() => {
                  setDirty(true);
                  setBackendName(b.name);
                  const firstProv = b.providers[0] ?? null;
                  const firstModel = firstProv?.models[0] ?? null;
                  setProviderId(firstProv?.id ?? "");
                  setModelSlug(firstModel?.slug ?? "");
                  setEffortValue(firstModel?.effort?.defaultValue ?? "");
                  setWorkspaceChoice(b.projects[0]?.workspaceRoot ?? CUSTOM_WORKSPACE);
                }}
              >
                {b.label}
              </button>
            ))}
          </div>
        </div>
      )}

      <div className="new-chat-field">
        <label className="new-chat-label">Project</label>
        {projects.length > 0 ? (
          <>
            <select
              className="new-chat-select"
              value={
                workspaceChoice === CUSTOM_WORKSPACE
                  ? CUSTOM_WORKSPACE
                  : effectiveWorkspace
              }
              disabled={busy}
              onChange={(e) => {
                setDirty(true);
                setWorkspaceChoice(e.target.value);
              }}
            >
              {projects.map((p) => (
                <option key={p.id} value={p.workspaceRoot}>
                  {p.title}
                </option>
              ))}
              <option value={CUSTOM_WORKSPACE}>Custom path…</option>
            </select>
            {workspaceChoice === CUSTOM_WORKSPACE && (
              <input
                type="text"
                placeholder="/path/to/workspace"
                value={customPath}
                disabled={busy}
                onChange={(e) => {
                  setDirty(true);
                  setCustomPath(e.target.value);
                }}
              />
            )}
          </>
        ) : (
          <input
            type="text"
            placeholder="/path/to/workspace"
            value={customPath}
            disabled={busy}
            onChange={(e) => {
              setDirty(true);
              setCustomPath(e.target.value);
            }}
          />
        )}
      </div>

      {providers.length > 0 && (
        <div className="new-chat-field">
          <label className="new-chat-label">Harness</label>
          <div className="new-chat-chips">
            {providers.map((p) => (
              <button
                key={p.id}
                type="button"
                className={`chip ${activeProvider?.id === p.id ? "chosen" : ""}`}
                disabled={busy}
                onClick={() => handleSelectProvider(p.id)}
              >
                {p.name}
              </button>
            ))}
          </div>
        </div>
      )}

      {models.length > 0 && (
        <div className="new-chat-field">
          <label className="new-chat-label">Model</label>
          <select
            className="new-chat-select"
            value={activeModel?.slug ?? ""}
            disabled={busy}
            onChange={(e) => handleSelectModel(e.target.value)}
          >
            {models.map((m) => (
              <option key={m.slug} value={m.slug}>
                {m.name}
              </option>
            ))}
          </select>
        </div>
      )}

      {effortDesc && effortDesc.values.length > 0 && (
        <div className="new-chat-field">
          <label className="new-chat-label">{effortDesc.label}</label>
          <div className="new-chat-chips">
            {effortDesc.values.map((v) => (
              <button
                key={v.id}
                type="button"
                className={`chip ${activeEffort === v.id ? "chosen" : ""}`}
                disabled={busy}
                onClick={() => {
                  setDirty(true);
                  setEffortValue(v.id);
                }}
              >
                {v.label}
              </button>
            ))}
          </div>
        </div>
      )}

      {error && (
        <div className="muted" style={{ color: "var(--red)" }}>
          {error}
        </div>
      )}

      <div className="new-chat-actions">
        <button
          type="button"
          className="primary"
          style={{ flex: 1 }}
          disabled={!rpcReady || busy || !effectiveWorkspace}
          onClick={handleSubmit}
        >
          {busy ? "Starting…" : "Start chat"}
        </button>
      </div>
    </section>
  );
});
