package com.metawebthree.common.security;

import java.math.BigDecimal;
import java.nio.charset.StandardCharsets;
import java.security.MessageDigest;
import java.security.NoSuchAlgorithmException;
import java.util.HexFormat;
import javax.crypto.Mac;
import javax.crypto.spec.SecretKeySpec;

public final class PromotionOrderSigner {

    private PromotionOrderSigner() {
    }

    public static String sign(String secret, Payload payload) {
        return HexFormat.of().formatHex(hmac(secret, canonical(payload, true)));
    }

    public static boolean verify(String secret, Payload payload, String signature) {
        if (signature == null || signature.isBlank()) {
            return false;
        }
        byte[] expected = hmac(secret, canonical(payload, true));
        byte[] actual;
        try {
            actual = HexFormat.of().parseHex(signature);
        } catch (IllegalArgumentException error) {
            return false;
        }
        return MessageDigest.isEqual(expected, actual);
    }

    public static String fingerprint(Payload payload) {
        try {
            return HexFormat.of().formatHex(MessageDigest.getInstance("SHA-256")
                    .digest(canonical(payload, false).getBytes(StandardCharsets.UTF_8)));
        } catch (NoSuchAlgorithmException error) {
            throw new IllegalStateException("SHA-256 is unavailable", error);
        }
    }

    private static byte[] hmac(String secret, String payload) {
        if (secret == null || secret.length() < 32) {
            throw new IllegalStateException("Promotion order signing secret must contain at least 32 characters");
        }
        try {
            Mac mac = Mac.getInstance("HmacSHA256");
            mac.init(new SecretKeySpec(secret.getBytes(StandardCharsets.UTF_8), "HmacSHA256"));
            return mac.doFinal(payload.getBytes(StandardCharsets.UTF_8));
        } catch (Exception error) {
            throw new IllegalStateException("Unable to sign promotion order", error);
        }
    }

    private static String canonical(Payload payload, boolean includeTimestamp) {
        StringBuilder value = new StringBuilder();
        append(value, payload.userId());
        append(value, payload.productId());
        append(value, payload.skuId());
        append(value, payload.skuCode());
        append(value, payload.quantity());
        append(value, payload.shippingAddressId());
        append(value, payload.promotionType());
        append(value, payload.promotionId());
        append(value, payload.unitPrice() == null ? null : payload.unitPrice().stripTrailingZeros().toPlainString());
        append(value, payload.idempotencyKey());
        if (includeTimestamp) {
            append(value, payload.timestamp());
        }
        return value.toString();
    }

    private static void append(StringBuilder target, Object field) {
        String value = field == null ? "" : field.toString();
        target.append(value.length()).append(':').append(value);
    }

    public record Payload(
            Long userId,
            Long productId,
            Long skuId,
            String skuCode,
            Integer quantity,
            Long shippingAddressId,
            String promotionType,
            Long promotionId,
            BigDecimal unitPrice,
            String idempotencyKey,
            long timestamp) {
    }
}
