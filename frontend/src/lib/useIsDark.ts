import { useEffect, useState } from "react";

/**
 * Indica si la página está en modo oscuro (clase `dark` en `<html>`).
 * Se actualiza al cambiar el tema, para que las gráficas de Recharts
 * recalculen los colores de sus ticks (los `fill` no heredan CSS).
 */
export function useIsDark(): boolean {
  const [isDark, setIsDark] = useState(() =>
    document.documentElement.classList.contains("dark")
  );

  useEffect(() => {
    const root = document.documentElement;
    const sync = () => setIsDark(root.classList.contains("dark"));
    sync();
    const observer = new MutationObserver(sync);
    observer.observe(root, { attributes: true, attributeFilter: ["class"] });
    return () => observer.disconnect();
  }, []);

  return isDark;
}
