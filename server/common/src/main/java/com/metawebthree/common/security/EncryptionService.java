package com.metawebthree.common.security;

import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Value;

import jakarta.annotation.PostConstruct;
import javax.crypto.Cipher;
import javax.crypto.Mac;
import javax.crypto.SecretKey;
import javax.crypto.SecretKeyFactory;
import javax.crypto.spec.PBEKeySpec;
import javax.crypto.spec.SecretKeySpec;
import java.nio.charset.StandardCharsets;
import java.util.Base64;
import java.util.Arrays;
import java.util.Locale;
import java.nio.ByteBuffer;
import java.security.SecureRandom;
import javax.crypto.spec.GCMParameterSpec;

@Slf4j
public class EncryptionService {
    
    private static final String AES_ALGORITHM = "AES";
    private static final String AES_GCM_TRANSFORMATION = "AES/GCM/NoPadding";
    private static final String LEGACY_AES_TRANSFORMATION = "AES/ECB/PKCS5Padding";
    private static final String GCM_PREFIX = "gcm:v1:";
    private static final int GCM_IV_LENGTH = 12;
    private static final int GCM_TAG_LENGTH = 128;
    private static final SecureRandom SECURE_RANDOM = new SecureRandom();
    private static final int PBKDF2_ITERATIONS = 65536;
    private static final int PBKDF2_KEY_LENGTH = 256;
    
    @Value("${security.encryption.password}")
    private String encryptionPassword;
    
    @Value("${security.encryption.salt}")
    private String encryptionSalt;
    
    private SecretKey secretKey;
    private SecretKey lookupIndexKey;

    @PostConstruct
    public void init() {
        try {
            validateEncryptionConfiguration();
            secretKey = deriveSecretKey();
            lookupIndexKey = deriveLookupIndexKey();
            log.info("EncryptionService initialized successfully");
        } catch (Exception exception) {
            log.error("Failed to initialize EncryptionService", exception);
            throw new IllegalStateException("Encryption initialization failed", exception);
        }
    }

    private void validateEncryptionConfiguration() {
        if (encryptionPassword == null || encryptionPassword.getBytes(StandardCharsets.UTF_8).length < 32) {
            throw new IllegalStateException("security.encryption.password must contain at least 32 UTF-8 bytes");
        }
        if (encryptionSalt == null || encryptionSalt.getBytes(StandardCharsets.UTF_8).length < 16) {
            throw new IllegalStateException("security.encryption.salt must contain at least 16 UTF-8 bytes");
        }
    }

    private SecretKey deriveSecretKey() throws Exception {
        char[] password = encryptionPassword.toCharArray();
        PBEKeySpec specification = new PBEKeySpec(
                password, encryptionSalt.getBytes(StandardCharsets.UTF_8),
                PBKDF2_ITERATIONS, PBKDF2_KEY_LENGTH);
        try {
            SecretKey derived = SecretKeyFactory.getInstance("PBKDF2WithHmacSHA256")
                    .generateSecret(specification);
            return new SecretKeySpec(derived.getEncoded(), AES_ALGORITHM);
        } finally {
            specification.clearPassword();
            Arrays.fill(password, '\0');
        }
    }

    public String encrypt(String plaintext) {
        if (plaintext == null || plaintext.isEmpty()) return plaintext;
        try {
            return encryptGcm(plaintext);
        } catch (Exception exception) {
            log.error("Encryption failed", exception);
            throw new IllegalStateException("Encryption failed", exception);
        }
    }

    private String encryptGcm(String plaintext) throws Exception {
        byte[] iv = new byte[GCM_IV_LENGTH];
        SECURE_RANDOM.nextBytes(iv);
        Cipher cipher = Cipher.getInstance(AES_GCM_TRANSFORMATION);
        cipher.init(Cipher.ENCRYPT_MODE, secretKey, new GCMParameterSpec(GCM_TAG_LENGTH, iv));
        byte[] encrypted = cipher.doFinal(plaintext.getBytes(StandardCharsets.UTF_8));
        byte[] payload = ByteBuffer.allocate(iv.length + encrypted.length).put(iv).put(encrypted).array();
        return GCM_PREFIX + Base64.getEncoder().encodeToString(payload);
    }

    public String decrypt(String ciphertext) {
        if (ciphertext == null || ciphertext.isEmpty()) return ciphertext;
        try {
            return ciphertext.startsWith(GCM_PREFIX)
                    ? decryptGcm(ciphertext.substring(GCM_PREFIX.length()))
                    : decryptLegacy(ciphertext);
        } catch (Exception exception) {
            log.error("Decryption failed", exception);
            throw new IllegalStateException("Decryption failed", exception);
        }
    }

    private String decryptGcm(String encodedPayload) throws Exception {
        byte[] payload = Base64.getDecoder().decode(encodedPayload);
        if (payload.length <= GCM_IV_LENGTH) throw new IllegalArgumentException("Invalid GCM ciphertext");
        byte[] iv = Arrays.copyOfRange(payload, 0, GCM_IV_LENGTH);
        byte[] encrypted = Arrays.copyOfRange(payload, GCM_IV_LENGTH, payload.length);
        Cipher cipher = Cipher.getInstance(AES_GCM_TRANSFORMATION);
        cipher.init(Cipher.DECRYPT_MODE, secretKey, new GCMParameterSpec(GCM_TAG_LENGTH, iv));
        return new String(cipher.doFinal(encrypted), StandardCharsets.UTF_8);
    }

    private String decryptLegacy(String ciphertext) throws Exception {
        Cipher cipher = Cipher.getInstance(LEGACY_AES_TRANSFORMATION);
        cipher.init(Cipher.DECRYPT_MODE, secretKey);
        byte[] decrypted = cipher.doFinal(Base64.getDecoder().decode(ciphertext));
        return new String(decrypted, StandardCharsets.UTF_8);
    }

    private SecretKey deriveLookupIndexKey() throws Exception {
        char[] password = encryptionPassword.toCharArray();
        byte[] purposeSalt = (encryptionSalt + ":lookup-index:v1").getBytes(StandardCharsets.UTF_8);
        PBEKeySpec specification = new PBEKeySpec(password, purposeSalt, PBKDF2_ITERATIONS, PBKDF2_KEY_LENGTH);
        try {
            SecretKey derived = SecretKeyFactory.getInstance("PBKDF2WithHmacSHA256")
                    .generateSecret(specification);
            return new SecretKeySpec(derived.getEncoded(), "HmacSHA256");
        } finally {
            specification.clearPassword();
            Arrays.fill(password, '\0');
            Arrays.fill(purposeSalt, (byte) 0);
        }
    }

    public String blindIndexEmail(String email) {
        if (email == null || email.isBlank()) return email;
        return createBlindIndex("email", email.trim().toLowerCase(Locale.ROOT));
    }

    public String blindIndexPhone(String phone) {
        if (phone == null || phone.isBlank()) return phone;
        String normalized = phone.trim().replaceAll("[^0-9+]", "");
        if (normalized.startsWith("+")) {
            normalized = "+" + normalized.substring(1).replace("+", "");
        } else {
            normalized = normalized.replace("+", "");
        }
        return createBlindIndex("phone", normalized);
    }

    private String createBlindIndex(String field, String normalizedValue) {
        try {
            Mac mac = Mac.getInstance("HmacSHA256");
            mac.init(lookupIndexKey);
            byte[] digest = mac.doFinal((field + ":v1:" + normalizedValue).getBytes(StandardCharsets.UTF_8));
            return "hmac:v1:" + Base64.getUrlEncoder().withoutPadding().encodeToString(digest);
        } catch (Exception exception) {
            throw new IllegalStateException("Blind index generation failed", exception);
        }
    }

    public String encryptPhone(String phone) {
        return encryptLookupField(phone);
    }

    public String encryptLegacyPhone(String phone) {
        if (phone == null || phone.isEmpty()) return phone;
        return encryptLookupValue(phone);
    }

    public String encryptLegacyEmail(String email) {
        if (email == null || email.isEmpty()) return email;
        return encryptLookupValue(email);
    }

    private String encryptLookupField(String value) {
        if (value == null || value.isEmpty()) return value;
        String plaintext = isCiphertext(value) ? decrypt(value) : value;
        return encrypt(plaintext);
    }

    private String encryptLookupValue(String value) {
        String plaintext = isCiphertext(value) ? decrypt(value) : value;
        try {
            Cipher cipher = Cipher.getInstance(LEGACY_AES_TRANSFORMATION);
            cipher.init(Cipher.ENCRYPT_MODE, secretKey);
            byte[] encrypted = cipher.doFinal(plaintext.getBytes(StandardCharsets.UTF_8));
            return Base64.getEncoder().encodeToString(encrypted);
        } catch (Exception exception) {
            log.error("Deterministic lookup encryption failed", exception);
            throw new IllegalStateException("Deterministic lookup encryption failed", exception);
        }
    }

    public String encryptIfNeeded(String value) {
        if (value == null || value.isEmpty()) {
            return value;
        }
        if (isCiphertext(value)) {
            decrypt(value);
            return value;
        }
        return encrypt(value);
    }

    private boolean isPlainPhone(String value) {
        if (!value.matches("[+()0-9\\s-]+")) {
            return false;
        }
        int digits = value.replaceAll("\\D", "").length();
        return digits >= 7 && digits <= 15;
    }

    private boolean isCiphertext(String value) {
        try {
            if (value.startsWith(GCM_PREFIX)) return true;
            byte[] decoded = Base64.getDecoder().decode(value);
            return decoded.length > 0 && decoded.length % 16 == 0;
        } catch (IllegalArgumentException exception) {
            return false;
        }
    }

    public String decryptPhone(String encryptedPhone) {
        if (encryptedPhone == null || encryptedPhone.isEmpty()) return encryptedPhone;
        if (isCiphertext(encryptedPhone)) return decrypt(encryptedPhone);
        return isPlainPhone(encryptedPhone) ? encryptedPhone : decrypt(encryptedPhone);
    }

    public String encryptIdCard(String idCard) {
        if (idCard == null || idCard.isEmpty()) {
            return idCard;
        }
        return encrypt(idCard);
    }

    public String decryptIdCard(String encryptedIdCard) {
        return decrypt(encryptedIdCard);
    }

    public String encryptEmail(String email) {
        return encryptLookupField(email);
    }

    public String decryptEmail(String encryptedEmail) {
        if (encryptedEmail == null || encryptedEmail.isEmpty() || encryptedEmail.contains("@")) {
            return encryptedEmail;
        }
        return decrypt(encryptedEmail);
    }

}
