package com.metawebthree.common.security;

import org.junit.jupiter.api.Test;
import org.springframework.beans.factory.annotation.Autowired;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.test.context.ContextConfiguration;
import org.springframework.test.context.TestPropertySource;

import static org.junit.jupiter.api.Assertions.*;

import javax.crypto.Cipher;
import javax.crypto.SecretKeyFactory;
import javax.crypto.spec.PBEKeySpec;
import javax.crypto.spec.SecretKeySpec;
import java.nio.charset.StandardCharsets;
import java.util.Base64;

@SpringBootTest
@ContextConfiguration(classes = EncryptionServiceTest.TestConfig.class)
@TestPropertySource(properties = {
    "security.encryption.password=test-encryption-password-with-at-least-32-bytes",
    "security.encryption.salt=test-encryption-salt-2026"
})
public class EncryptionServiceTest {

    @Autowired
    private EncryptionService encryptionService;

    @Configuration
    static class TestConfig {
        @Bean
        public EncryptionService encryptionService() {
            return new EncryptionService();
        }
    }

    @Test
    public void testEncryptDecryptPhone() {
        String originalPhone = "13800138000";
        String encrypted = encryptionService.encryptPhone(originalPhone);
        String decrypted = encryptionService.decryptPhone(encrypted);
        assertNotNull(encrypted);
        assertNotNull(decrypted);
        assertEquals(originalPhone, decrypted);
        assertNotEquals(originalPhone, encrypted);
    }

    @Test
    public void testEncryptDecryptEmail() {
        String originalEmail = "test@example.com";
        String encrypted = encryptionService.encryptEmail(originalEmail);
        String decrypted = encryptionService.decryptEmail(encrypted);
        assertNotNull(encrypted);
        assertNotNull(decrypted);
        assertEquals(originalEmail, decrypted);
        assertNotEquals(originalEmail, encrypted);
    }

    @Test
    public void testEncryptDecryptIdCard() {
        String originalIdCard = "110101199003078274";
        String encrypted = encryptionService.encryptIdCard(originalIdCard);
        String decrypted = encryptionService.decryptIdCard(encrypted);
        assertNotNull(encrypted);
        assertNotNull(decrypted);
        assertEquals(originalIdCard, decrypted);
        assertNotEquals(originalIdCard, encrypted);
    }

    @Test
    public void testEncryptDecryptGeneric() {
        String plaintext = "Sensitive Data 123!@#";
        String encrypted = encryptionService.encrypt(plaintext);
        String decrypted = encryptionService.decrypt(encrypted);
        assertNotNull(encrypted);
        assertNotNull(decrypted);
        assertEquals(plaintext, decrypted);
        assertNotEquals(plaintext, encrypted);
    }

    @Test
    public void testEncryptNullAndEmpty() {
        assertNull(encryptionService.encrypt(null));
        assertNull(encryptionService.decrypt(null));
        assertEquals("", encryptionService.encrypt(""));
        assertEquals("", encryptionService.decrypt(""));
    }

    @Test
    public void testEncryptionUsesUniqueNonce() {
        String plaintext = "TestConsistency";
        String encrypted1 = encryptionService.encrypt(plaintext);
        String encrypted2 = encryptionService.encrypt(plaintext);
        assertNotEquals(encrypted1, encrypted2);
        assertEquals(plaintext, encryptionService.decrypt(encrypted1));
        assertEquals(plaintext, encryptionService.decrypt(encrypted2));
    }

    @Test
    public void testSearchableFieldsUseAuthenticatedEncryption() {
        String email = "lookup@example.com";
        String phone = "+1 555 0100";
        String encryptedEmail = encryptionService.encryptEmail(email);
        String encryptedPhone = encryptionService.encryptPhone(phone);
        assertTrue(encryptedEmail.startsWith("gcm:v1:"));
        assertTrue(encryptedPhone.startsWith("gcm:v1:"));
        assertNotEquals(encryptedEmail, encryptionService.encryptEmail(email));
        assertNotEquals(encryptedPhone, encryptionService.encryptPhone(phone));
        assertEquals(email, encryptionService.decryptEmail(encryptedEmail));
        assertEquals(phone, encryptionService.decryptPhone(encryptedPhone));
    }

    @Test
    public void testLegacySearchableCiphertextRemainsReadableAndQueryable() {
        String email = "legacy@example.com";
        String phone = "+1 555 0100";
        String legacyEmail = encryptionService.encryptLegacyEmail(email);
        String legacyPhone = encryptionService.encryptLegacyPhone(phone);
        assertEquals(legacyEmail, encryptionService.encryptLegacyEmail(email));
        assertEquals(legacyPhone, encryptionService.encryptLegacyPhone(phone));
        assertEquals(email, encryptionService.decryptEmail(legacyEmail));
        assertEquals(phone, encryptionService.decryptPhone(legacyPhone));
        assertTrue(encryptionService.encryptEmail(legacyEmail).startsWith("gcm:v1:"));
        assertTrue(encryptionService.encryptPhone(legacyPhone).startsWith("gcm:v1:"));
    }

    @Test
    public void testBlindIndexesAreStableAndFieldSeparated() {
        String emailIndex = encryptionService.blindIndexEmail("User@Example.com");
        assertEquals(emailIndex, encryptionService.blindIndexEmail(" user@example.com "));
        assertTrue(emailIndex.startsWith("hmac:v1:"));
        assertFalse(emailIndex.contains("example"));

        String phoneIndex = encryptionService.blindIndexPhone("+1 (555) 0100");
        assertEquals(phoneIndex, encryptionService.blindIndexPhone("+1 555 0100"));
        assertNotEquals(phoneIndex, encryptionService.blindIndexEmail("+1 555 0100"));
        assertTrue(phoneIndex.startsWith("hmac:v1:"));
    }

    @Test
    public void testBlindIndexesPreserveNullAndEmptyValues() {
        assertNull(encryptionService.blindIndexEmail(null));
        assertEquals("", encryptionService.blindIndexEmail(""));
        assertNull(encryptionService.blindIndexPhone(null));
        assertEquals("", encryptionService.blindIndexPhone(""));
    }

    @Test
    public void testLegacyCiphertextRemainsReadable() throws Exception {
        String plaintext = "Legacy Sensitive Data";
        assertEquals(plaintext, encryptionService.decrypt(encryptLegacy(plaintext)));
    }

    @Test
    public void testAuthenticatedCiphertextRejectsTampering() {
        String encrypted = encryptionService.encrypt("Authenticated Data");
        char replacement = encrypted.charAt(encrypted.length() - 1) == 'A' ? 'B' : 'A';
        String tampered = encrypted.substring(0, encrypted.length() - 1) + replacement;
        assertThrows(IllegalStateException.class, () -> encryptionService.decrypt(tampered));
    }

    private String encryptLegacy(String plaintext) throws Exception {
        PBEKeySpec specification = new PBEKeySpec(
                "test-encryption-password-with-at-least-32-bytes".toCharArray(),
                "test-encryption-salt-2026".getBytes(StandardCharsets.UTF_8),
                65536,
                256);
        byte[] key = SecretKeyFactory.getInstance("PBKDF2WithHmacSHA256")
                .generateSecret(specification).getEncoded();
        specification.clearPassword();
        Cipher cipher = Cipher.getInstance("AES/ECB/PKCS5Padding");
        cipher.init(Cipher.ENCRYPT_MODE, new SecretKeySpec(key, "AES"));
        return Base64.getEncoder().encodeToString(cipher.doFinal(plaintext.getBytes(StandardCharsets.UTF_8)));
    }
}
