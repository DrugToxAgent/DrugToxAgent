import { Link } from "react-router-dom";

export default function NotFoundPage() {
  return (
    <div style={{ maxWidth: 560, margin: "0 auto", padding: "44px 24px" }}>
      <div className="section-num">404</div>
      <h1 style={{ fontSize: 28, margin: "6px 0 8px" }}>Page not found</h1>
      <p className="muted">The requested workbench route does not exist.</p>
      <Link to="/" className="mono readable-meta">
        Back to home
      </Link>
    </div>
  );
}
