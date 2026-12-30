package com.metawebthree.wallet.infrastructure.solana;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.http.HttpEntity;
import org.springframework.http.HttpHeaders;
import org.springframework.http.MediaType;
import org.springframework.stereotype.Component;
import org.springframework.web.client.RestTemplate;

import java.math.BigInteger;
import java.util.List;
import java.util.Map;

@Component
public class SolanaRpcClient {

    private final RestTemplate restTemplate;
    private final String rpcUrl;

    public SolanaRpcClient(
            RestTemplate restTemplate,
            @Value("${blockchain.solana.rpc-url}") String rpcUrl) {
        this.restTemplate = restTemplate;
        this.rpcUrl = rpcUrl;
    }

    public BigInteger getBalance(String pubkey) {
        Map<String, Object> result = requireMap(call("getBalance", List.of(pubkey)));
        return new BigInteger(result.get("value").toString());
    }

    public Map<String, Object> getAccountInfo(String pubkey) {
        return requireMap(call("getAccountInfo", List.of(pubkey, Map.of("encoding", "jsonParsed"))));
    }

    public Map<String, Object> getTokenSupply(String mint) {
        return requireMap(call("getTokenSupply", List.of(mint)));
    }

    public Map<String, Object> getTokenAccountBalance(String tokenAccount) {
        return requireMap(call("getTokenAccountBalance", List.of(tokenAccount)));
    }

    public String sendTransaction(String signedTransaction) {
        Object result = call("sendTransaction", List.of(signedTransaction, Map.of("encoding", "base64")));
        if (!(result instanceof String signature) || signature.isBlank()) {
            throw new IllegalStateException("Solana RPC returned an invalid transaction signature");
        }
        return signature;
    }

    public Map<String, Object> getTransaction(String signature) {
        return requireMap(call("getTransaction", List.of(
                signature,
                Map.of("encoding", "jsonParsed", "maxSupportedTransactionVersion", 0))));
    }

    public long getSlot() {
        Object result = call("getSlot", List.of());
        if (!(result instanceof Number slot)) {
            throw new IllegalStateException("Solana RPC returned an invalid slot");
        }
        return slot.longValue();
    }

    public Map<String, Object> getLatestBlockhash() {
        Map<String, Object> result = requireMap(call("getLatestBlockhash", List.of()));
        return requireMap(result.get("value"));
    }

    private Object call(String method, List<Object> params) {
        HttpHeaders headers = new HttpHeaders();
        headers.setContentType(MediaType.APPLICATION_JSON);
        Map<String, Object> body = Map.of(
                "jsonrpc", "2.0",
                "id", 1,
                "method", method,
                "params", params);
        Map<?, ?> response = restTemplate.postForObject(
                rpcUrl,
                new HttpEntity<>(body, headers),
                Map.class);
        if (response == null) {
            throw new IllegalStateException("Solana RPC returned an empty response for " + method);
        }
        Object errorValue = response.get("error");
        if (errorValue instanceof Map<?, ?> error) {
            throw new IllegalStateException("Solana RPC error: " + error.get("message"));
        }
        if (!response.containsKey("result")) {
            throw new IllegalStateException("Solana RPC response is missing result for " + method);
        }
        return response.get("result");
    }

    private Map<String, Object> requireMap(Object value) {
        if (!(value instanceof Map<?, ?> map)) {
            throw new IllegalStateException("Solana RPC returned an invalid object result");
        }
        @SuppressWarnings("unchecked")
        Map<String, Object> result = (Map<String, Object>) map;
        return result;
    }
}
