package com.metawebthree.user.application;

import com.metawebthree.user.domain.model.MemberAddress;
import com.metawebthree.user.domain.repository.MemberAddressRepository;
import org.junit.jupiter.api.BeforeEach;
import org.junit.jupiter.api.Test;

import java.util.List;
import java.util.Optional;

import static org.junit.jupiter.api.Assertions.assertEquals;
import static org.junit.jupiter.api.Assertions.assertNull;
import static org.junit.jupiter.api.Assertions.assertThrows;
import static org.mockito.ArgumentMatchers.any;
import static org.mockito.Mockito.mock;
import static org.mockito.Mockito.never;
import static org.mockito.Mockito.verify;
import static org.mockito.Mockito.when;

class MemberAddressApplicationServiceTest {

    private MemberAddressRepository repository;
    private MemberAddressApplicationService service;

    @BeforeEach
    void setUp() {
        repository = mock(MemberAddressRepository.class);
        service = new MemberAddressApplicationService(repository);
    }

    private MemberAddress address(Long memberId, String name, String phone, boolean isDefault) {
        MemberAddress address = new MemberAddress();
        address.setMemberId(memberId);
        address.setName(name);
        address.setPhoneNumber(phone);
        address.setDefaultStatus(isDefault);
        return address;
    }

    @Test
    void addAddressUsesAuthenticatedMemberIdAndClearsDefault() {
        MemberAddress address = address(99L, "Alice", "13800000000", true);

        service.addAddress(7L, address);

        assertEquals(7L, address.getMemberId());
        verify(repository).clearDefaultStatus(7L);
        verify(repository).save(address);
    }

    @Test
    void addAddressDoesNotClearDefaultForRegularAddress() {
        service.addAddress(7L, address(99L, "Alice", "13800000000", false));

        verify(repository, never()).clearDefaultStatus(any());
        verify(repository).save(any(MemberAddress.class));
    }

    @Test
    void addAddressRejectsMissingMemberId() {
        assertThrows(IllegalArgumentException.class, () -> service.addAddress(null, address(7L, "Alice", "13800000000", false)));
        verify(repository, never()).save(any());
    }

    @Test
    void addAddressRejectsMissingName() {
        assertThrows(IllegalArgumentException.class, () -> service.addAddress(7L, address(7L, null, "13800000000", false)));
        verify(repository, never()).save(any());
    }

    @Test
    void addAddressRejectsMissingPhone() {
        assertThrows(IllegalArgumentException.class, () -> service.addAddress(7L, address(7L, "Alice", null, false)));
        verify(repository, never()).save(any());
    }

    @Test
    void updateAddressRejectsNullPayload() {
        assertThrows(IllegalArgumentException.class, () -> service.updateAddress(7L, null));
        verify(repository, never()).updateForMember(any(), any());
    }

    @Test
    void updateAddressRequiresId() {
        assertThrows(IllegalArgumentException.class, () -> service.updateAddress(7L, address(7L, "Alice", "13800000000", false)));
        verify(repository, never()).save(any());
    }

    @Test
    void updateAddressRequiresOwnership() {
        MemberAddress address = address(7L, "Alice", "13800000000", false);
        address.setId(1L);
        when(repository.updateForMember(address, 7L)).thenReturn(false);

        assertThrows(IllegalArgumentException.class, () -> service.updateAddress(7L, address));
        verify(repository).updateForMember(address, 7L);
    }

    @Test
    void updateAddressUsesAuthenticatedMemberId() {
        MemberAddress address = address(99L, "Alice", "13800000000", false);
        address.setId(1L);
        when(repository.updateForMember(address, 7L)).thenReturn(true);

        service.updateAddress(7L, address);

        assertEquals(7L, address.getMemberId());
        verify(repository).updateForMember(address, 7L);
    }

    @Test
    void listAddressesRequiresMemberId() {
        assertThrows(IllegalArgumentException.class, () -> service.listAddresses(null));
    }

    @Test
    void getAddressByIdReturnsNullWhenNotOwned() {
        when(repository.findByIdAndMemberId(1L, 7L)).thenReturn(Optional.empty());

        assertNull(service.getAddressById(1L, 7L));
    }

    @Test
    void getAddressByIdReturnsOwnedAddress() {
        MemberAddress stored = address(7L, "Alice", "13800000000", false);
        stored.setId(1L);
        when(repository.findByIdAndMemberId(1L, 7L)).thenReturn(Optional.of(stored));

        assertEquals("Alice", service.getAddressById(1L, 7L).getName());
    }

    @Test
    void removeAddressRequiresId() {
        assertThrows(IllegalArgumentException.class, () -> service.removeAddress(null, 7L));
    }

    @Test
    void removeAddressRejectsAddressOwnedByAnotherMember() {
        when(repository.deleteByIdAndMemberId(1L, 7L)).thenReturn(false);

        assertThrows(IllegalArgumentException.class, () -> service.removeAddress(1L, 7L));
        verify(repository).deleteByIdAndMemberId(1L, 7L);
    }

    @Test
    void removeAddressDeletesOnlyOwnedAddress() {
        when(repository.deleteByIdAndMemberId(1L, 7L)).thenReturn(true);

        service.removeAddress(1L, 7L);

        verify(repository).deleteByIdAndMemberId(1L, 7L);
    }

    @Test
    void listAddressesReturnsRepositoryResult() {
        when(repository.findByMemberId(7L)).thenReturn(List.of(address(7L, "Alice", "13800000000", false)));

        assertEquals(1, service.listAddresses(7L).size());
    }
}
