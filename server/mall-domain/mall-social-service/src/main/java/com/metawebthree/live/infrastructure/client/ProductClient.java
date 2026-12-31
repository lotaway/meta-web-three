package com.metawebthree.live.infrastructure.client;

import com.metawebthree.live.domain.ports.ProductPort;
import org.springframework.stereotype.Component;

@Component
public class ProductClient implements ProductPort {

    @Override
    public Object getProductById(Long productId) {
        throw new IllegalStateException("Live product catalog integration is not configured");
    }

    @Override
    public Boolean reduceStock(Long productId, Integer quantity) {
        return false;
    }
}
