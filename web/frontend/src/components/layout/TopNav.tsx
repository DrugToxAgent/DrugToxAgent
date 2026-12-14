import { Link, NavLink } from "react-router-dom";

const navLinkStyle = ({ isActive }: { isActive: boolean }) => ({
  color: isActive ? "var(--text)" : "var(--text-muted)",
  borderBottom: isActive ? "1px solid var(--accent)" : "1px solid transparent",
  padding: "2px 0",
});

export default function TopNav() {
  return (
    <header
      style={{
        borderBottom: "var(--hairline)",
        background: "rgba(15, 23, 42, 0.92)",
        backdropFilter: "blur(10px)",
        position: "sticky",
        top: 0,
        zIndex: 20,
      }}
    >
      <div
        style={{
          maxWidth: "var(--content-max)",
          margin: "0 auto",
          padding: "10px 24px",
          display: "flex",
          alignItems: "center",
          justifyContent: "space-between",
          gap: 16,
        }}
      >
        <Link
          to="/"
          style={{
            color: "var(--text)",
            fontWeight: 700,
            letterSpacing: 0,
            textDecoration: "none",
            whiteSpace: "nowrap",
          }}
        >
          DrugToxAgent
        </Link>
        <nav
          className="mono"
          style={{
            display: "flex",
            alignItems: "center",
            gap: 16,
            fontSize: 12,
            textTransform: "uppercase",
          }}
        >
          <NavLink to="/" style={navLinkStyle}>
            Home
          </NavLink>
          <NavLink to="/case/fostamatinib" style={navLinkStyle}>
            Case
          </NavLink>
          <NavLink to="/methods" style={navLinkStyle}>
            Methods
          </NavLink>
        </nav>
      </div>
    </header>
  );
}
