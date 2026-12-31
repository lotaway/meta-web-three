package com.metawebthree.groupbuying.infrastructure.client;

import org.apache.dubbo.config.annotation.DubboReference;
import org.springframework.stereotype.Component;

import com.metawebthree.common.generated.rpc.GetProductDetailRequest;
import com.metawebthree.common.generated.rpc.GetProductDetailResponse;
import com.metawebthree.common.generated.rpc.ProductDetailProto;
import com.metawebthree.common.generated.rpc.ProductService;
import com.metawebthree.groupbuying.domain.ports.CatalogPort;

@Component
public class CatalogClient implements CatalogPort {

    @DubboReference(check = false, lazy = true)
    private ProductService productService;

    @Override
    public ProductDetailProto getProductById(Long productId) {
        if (productId == null || productId <= 0) {
            throw new IllegalArgumentException("A valid product ID is required");
        }
        GetProductDetailResponse response = productService.getProductDetail(
                GetProductDetailRequest.newBuilder().setProductId(productId).build());
        if (response == null || !response.hasProduct() || response.getProduct().getSkuId() <= 0) {
            throw new IllegalStateException("Product or sellable SKU was not found");
        }
        return response.getProduct();
    }
}
