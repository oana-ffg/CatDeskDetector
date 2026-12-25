//! The outgoing HTTP boundary shared by webhooks, issue reports and updates.
//!
//! Everything goes through [`HttpTransport`], so tests can substitute a stub and
//! never contact a real service.

use std::error::Error;
use std::fmt;
use std::io::Read;
use std::time::Duration;
use url::Url;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Method {
    Get,
    Post,
}

impl Method {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Get => "GET",
            Self::Post => "POST",
        }
    }
}

/// Deliberately not `Debug`: bodies and headers can carry credentials.
#[derive(Clone)]
pub struct HttpRequest {
    pub method: Method,
    pub url: Url,
    pub headers: Vec<(&'static str, String)>,
    pub body: Vec<u8>,
    pub timeout: Duration,
    /// Larger responses are an error rather than being truncated.
    pub max_response_bytes: usize,
}

#[derive(Debug, Clone, Default)]
pub struct HttpResponse {
    pub status: u16,
    /// Names are lowercase.
    pub headers: Vec<(String, String)>,
    pub body: Vec<u8>,
}

impl HttpResponse {
    pub fn header(&self, lowercase_name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(name, _)| name == lowercase_name)
            .map(|(_, value)| value.as_str())
    }
}

/// No usable response arrived. Never contains the URL, which may hold a token.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TransportError(pub String);

impl fmt::Display for TransportError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl Error for TransportError {}

impl From<reqwest::Error> for TransportError {
    fn from(error: reqwest::Error) -> Self {
        let error = error.without_url();
        let mut text = error.to_string();
        let mut source = error.source();
        while let Some(cause) = source {
            text.push_str(": ");
            text.push_str(&cause.to_string());
            source = cause.source();
        }
        Self(text)
    }
}

/// Implementations must not follow redirects or store cookies.
pub trait HttpTransport: Send + Sync {
    fn send(&self, request: &HttpRequest) -> Result<HttpResponse, TransportError>;
}

/// The production transport.
///
/// It blocks, so create and use it on a plain thread or inside
/// `tokio::task::spawn_blocking`, never directly in an async task.
pub struct ReqwestTransport {
    client: reqwest::blocking::Client,
}

impl ReqwestTransport {
    pub fn new() -> Result<Self, TransportError> {
        let client = reqwest::blocking::Client::builder()
            .redirect(reqwest::redirect::Policy::none())
            .user_agent(concat!("CatDeskDetector/", env!("CARGO_PKG_VERSION")))
            .build()?;
        Ok(Self { client })
    }
}

impl HttpTransport for ReqwestTransport {
    fn send(&self, request: &HttpRequest) -> Result<HttpResponse, TransportError> {
        let method = match request.method {
            Method::Get => reqwest::Method::GET,
            Method::Post => reqwest::Method::POST,
        };
        let mut builder = self
            .client
            .request(method, request.url.clone())
            .timeout(request.timeout)
            .body(request.body.clone());
        for (name, value) in &request.headers {
            builder = builder.header(*name, value);
        }
        let response = builder.send()?;
        let status = response.status().as_u16();
        let headers = response
            .headers()
            .iter()
            .filter_map(|(name, value)| {
                Some((name.as_str().to_owned(), value.to_str().ok()?.to_owned()))
            })
            .collect();
        let mut body = Vec::new();
        response
            .take(request.max_response_bytes as u64 + 1)
            .read_to_end(&mut body)
            .map_err(|error| TransportError(format!("could not read the response: {error}")))?;
        if body.len() > request.max_response_bytes {
            return Err(TransportError(format!(
                "the response exceeds {} bytes",
                request.max_response_bytes
            )));
        }
        Ok(HttpResponse {
            status,
            headers,
            body,
        })
    }
}

#[cfg(test)]
pub(crate) mod testing {
    use super::*;
    use std::sync::Mutex;

    type Handler = dyn Fn(&HttpRequest) -> Result<HttpResponse, TransportError> + Send + Sync;

    /// Answers with a closure and remembers every request.
    pub struct StubTransport {
        handler: Box<Handler>,
        requests: Mutex<Vec<HttpRequest>>,
    }

    impl StubTransport {
        pub fn new(
            handler: impl Fn(&HttpRequest) -> Result<HttpResponse, TransportError>
            + Send
            + Sync
            + 'static,
        ) -> Self {
            Self {
                handler: Box::new(handler),
                requests: Mutex::default(),
            }
        }

        pub fn requests(&self) -> Vec<HttpRequest> {
            self.requests.lock().unwrap().clone()
        }
    }

    impl HttpTransport for StubTransport {
        fn send(&self, request: &HttpRequest) -> Result<HttpResponse, TransportError> {
            self.requests.lock().unwrap().push(request.clone());
            (self.handler)(request)
        }
    }

    pub fn reply(status: u16, body: &str) -> HttpResponse {
        HttpResponse {
            status,
            headers: Vec::new(),
            body: body.as_bytes().to_vec(),
        }
    }

    pub fn offline() -> TransportError {
        TransportError("connection refused".to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use std::net::TcpListener;
    use std::thread;

    /// Serves one canned response and returns the raw request it received.
    fn exchange(
        response: &'static str,
        max_response_bytes: usize,
    ) -> (Result<HttpResponse, TransportError>, String) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut received = Vec::new();
            let mut chunk = [0; 1024];
            while !received.ends_with(b"ping") {
                let read = stream.read(&mut chunk).unwrap();
                assert_ne!(read, 0, "the client closed early");
                received.extend_from_slice(&chunk[..read]);
            }
            stream.write_all(response.as_bytes()).unwrap();
            String::from_utf8(received).unwrap()
        });
        let result = ReqwestTransport::new().unwrap().send(&HttpRequest {
            method: Method::Post,
            url: Url::parse(&format!("http://{address}/hook?token=hidden")).unwrap(),
            headers: vec![("X-Test", "yes".to_owned())],
            body: b"ping".to_vec(),
            timeout: Duration::from_secs(10),
            max_response_bytes,
        });
        (result, server.join().unwrap())
    }

    #[test]
    fn sends_the_request_and_returns_redirects_unfollowed() {
        let (result, received) = exchange(
            "HTTP/1.1 302 Found\r\nLocation: http://127.0.0.1:1/\r\nContent-Length: 2\r\nConnection: close\r\n\r\nhi",
            2,
        );
        let response = result.unwrap();
        assert_eq!(response.status, 302);
        assert_eq!(response.header("location"), Some("http://127.0.0.1:1/"));
        assert_eq!(response.body, b"hi");
        assert!(received.starts_with("POST /hook?token=hidden HTTP/1.1\r\n"));
        assert!(received.to_lowercase().contains("x-test: yes\r\n"));
    }

    #[test]
    fn refuses_oversized_responses() {
        let (result, _) = exchange(
            "HTTP/1.1 200 OK\r\nContent-Length: 3\r\nConnection: close\r\n\r\nabc",
            2,
        );
        assert!(result.unwrap_err().0.contains("exceeds 2 bytes"));
    }

    #[test]
    fn connection_errors_do_not_reveal_the_url() {
        let port = {
            let listener = TcpListener::bind("127.0.0.1:0").unwrap();
            listener.local_addr().unwrap().port()
        };
        let error = ReqwestTransport::new()
            .unwrap()
            .send(&HttpRequest {
                method: Method::Get,
                url: Url::parse(&format!("http://127.0.0.1:{port}/?token=hidden")).unwrap(),
                headers: Vec::new(),
                body: Vec::new(),
                timeout: Duration::from_secs(10),
                max_response_bytes: 1,
            })
            .unwrap_err();
        assert!(!error.0.contains("hidden"), "{error}");
    }
}
