package com.metawebthree.aiwarehouse.infrastructure.client;

public interface AIClient {
    AIResponse invoke(AIRequest request);
    boolean isAvailable();
}
