"""
Context Graph - Decision traces for AI agents using Neo4j
"""

# Use the OS native certificate store for TLS connections (e.g. Neo4j Aura on Windows)
try:
    import truststore

    truststore.inject_into_ssl()
except ImportError:
    pass

__version__ = "0.1.0"
