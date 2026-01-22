// Integration test for Messages API

use serde_json::{Map, Value};
use vllm_router_rs::protocols::spec::{GenerationRequest, MessagesRequest};

#[test]
fn test_messages_request_generation_traits() {
    let mut payload = Map::new();
    payload.insert("model".to_string(), Value::String("test-model".to_string()));
    payload.insert("stream".to_string(), Value::Bool(true));
    payload.insert("logprobs".to_string(), Value::Bool(true));
    payload.insert("n".to_string(), Value::Number(3.into()));
    payload.insert(
        "messages".to_string(),
        Value::Array(vec![
            Value::Object({
                let mut msg = Map::new();
                msg.insert("role".to_string(), Value::String("user".to_string()));
                msg.insert(
                    "content".to_string(),
                    Value::Array(vec![
                        Value::Object({
                            let mut part = Map::new();
                            part.insert("type".to_string(), Value::String("text".to_string()));
                            part.insert(
                                "text".to_string(),
                                Value::String("Hello".to_string()),
                            );
                            part
                        }),
                        Value::Object({
                            let mut part = Map::new();
                            part.insert("type".to_string(), Value::String("text".to_string()));
                            part.insert(
                                "text".to_string(),
                                Value::String("world".to_string()),
                            );
                            part
                        }),
                    ]),
                );
                msg
            }),
        ]),
    );

    let request = MessagesRequest { payload };

    assert!(request.is_stream());
    assert_eq!(request.get_model(), Some("test-model"));
    assert_eq!(request.batch_size(), Some(3));
    assert!(request.return_logprobs());

    let routing_text = request.extract_text_for_routing();
    assert_eq!(routing_text, "Hello world");
}

#[test]
fn test_messages_request_routing_fallback() {
    let mut payload = Map::new();
    payload.insert("model".to_string(), Value::String("test-model".to_string()));
    payload.insert(
        "input".to_string(),
        Value::Array(vec![
            Value::Object({
                let mut part = Map::new();
                part.insert("type".to_string(), Value::String("text".to_string()));
                part.insert("text".to_string(), Value::String("Input".to_string()));
                part
            }),
            Value::Object({
                let mut part = Map::new();
                part.insert("type".to_string(), Value::String("text".to_string()));
                part.insert("text".to_string(), Value::String("text".to_string()));
                part
            }),
        ]),
    );

    let request = MessagesRequest { payload };

    let routing_text = request.extract_text_for_routing();
    assert_eq!(routing_text, "Input text");
}
